/* yolox_post.c - stage 3 of the camera pipeline: turn detector output into boxes.
 *
 * For every frame of a recorded clip, YOLOX-nano proposes 3549 candidate boxes
 * (one per grid cell at strides 8, 16 and 32 of a 416x416 input), each with 4
 * box numbers, an objectness score and 80 class scores. This program does what
 * every detector app does next, on the CPU:
 *
 *   decode   grid offsets -> pixel boxes; score = objectness x best class score
 *   filter   drop candidates below --conf
 *   sort     survivors by score
 *   NMS      for each class, drop a box that overlaps a better one by more than --iou
 *   rescale  back to the 640x480 camera frame
 *
 * Unlike stages 1 and 2, the work here depends on the frame: a busy scene
 * leaves more candidates above the threshold, and NMS is quadratic in them. So
 * this program runs over EVERY frame of the clip and times each one.
 *
 *   yolox_post --input /data/local/tmp/cam/det_out_clip.raw --frames 60 \
 *              --iterations 5 --conf 0.3 --iou 0.45
 *
 * Output (profiler.py scrapes "key: value" lines and key=value tokens):
 *   mean_us      mean time per frame, over the timed passes
 *   p50_us, p99_us, max_us   spread of the per-frame times
 *   frame_us=a,b,...         per-frame time, averaged over the timed passes
 *   frame_boxes=a,b,...      boxes kept per frame
 *   boxes_mean, candidates_mean, fingerprint
 *
 * --dump N prints the boxes of the first N frames, to check against
 * .models/camera/reference.json.
 */
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DET 416
#define NCAND 3549          /* 52*52 + 26*26 + 13*13 */
#define NCH 85              /* 4 box + 1 objectness + 80 classes */
#define NCLS 80
#define RATIO 0.65f         /* 416 / 640: camera frame -> detector input */

typedef struct { float x1, y1, x2, y2, score; int cls; } Box;

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

static int by_score(const void *a, const void *b) {
    float sa = ((const Box *)a)->score, sb = ((const Box *)b)->score;
    return (sa < sb) - (sa > sb);           /* descending */
}

static int by_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* grid x, grid y and stride of every candidate, in the detector's output order */
static float gx[NCAND], gy[NCAND], gs[NCAND];

static void make_grid(void) {
    static const int strides[3] = {8, 16, 32};
    int k = 0;
    for (int s = 0; s < 3; s++) {
        int n = DET / strides[s];
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++, k++) {
                gx[k] = (float)x; gy[k] = (float)y; gs[k] = (float)strides[s];
            }
    }
}

/* One frame: raw [3549][85] -> kept boxes. Returns how many were kept;
 * *cand gets how many passed the score threshold. */
static int postprocess(const float *raw, float conf, float iou, Box *work,
                       unsigned char *dead, Box *out, int *cand) {
    int n = 0;
    for (int i = 0; i < NCAND; i++) {
        const float *r = raw + (size_t)i * NCH;
        float obj = r[4];
        if (obj < conf) continue;           /* score <= obj, so this can never pass */
        int best = 0;
        float bs = r[5];
        for (int c = 1; c < NCLS; c++)
            if (r[5 + c] > bs) { bs = r[5 + c]; best = c; }
        float score = obj * bs;
        if (score < conf) continue;
        float cx = (r[0] + gx[i]) * gs[i], cy = (r[1] + gy[i]) * gs[i];
        float w = expf(r[2]) * gs[i], h = expf(r[3]) * gs[i];
        Box b = { (cx - w / 2) / RATIO, (cy - h / 2) / RATIO,
                  (cx + w / 2) / RATIO, (cy + h / 2) / RATIO, score, best };
        work[n++] = b;
    }
    *cand = n;
    qsort(work, (size_t)n, sizeof(Box), by_score);
    memset(dead, 0, (size_t)n);
    int kept = 0;
    for (int i = 0; i < n; i++) {
        if (dead[i]) continue;
        Box a = work[i];
        out[kept++] = a;
        float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
        for (int j = i + 1; j < n; j++) {
            if (dead[j] || work[j].cls != a.cls) continue;
            Box b = work[j];
            float iw = fminf(a.x2, b.x2) - fmaxf(a.x1, b.x1);
            float ih = fminf(a.y2, b.y2) - fmaxf(a.y1, b.y1);
            if (iw <= 0 || ih <= 0) continue;
            float inter = iw * ih;
            float uni = area_a + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
            if (uni > 0 && inter / uni > iou) dead[j] = 1;
        }
    }
    return kept;
}

int main(int argc, char **argv) {
    const char *input = "/data/local/tmp/cam/det_out_clip.raw";
    int frames = 60, iterations = 5, warmup = 1, dump = 0;
    float conf = 0.3f, iou = 0.45f;
    for (int i = 1; i < argc; i += 2) {   /* every flag takes a value */
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (!v) { fprintf(stderr, "ERROR: %s needs a value\n", a); return 1; }
        if (!strcmp(a, "--input")) input = v;
        else if (!strcmp(a, "--frames")) frames = atoi(v);
        else if (!strcmp(a, "--iterations")) iterations = atoi(v);
        else if (!strcmp(a, "--warmup")) warmup = atoi(v);
        else if (!strcmp(a, "--conf")) conf = (float)atof(v);
        else if (!strcmp(a, "--iou")) iou = (float)atof(v);
        else if (!strcmp(a, "--dump")) dump = atoi(v);
        else { fprintf(stderr, "ERROR: unknown arg: %s\n", a); return 1; }
    }
    if (frames <= 0 || iterations <= 0 || warmup < 0) {
        fprintf(stderr, "ERROR: --frames and --iterations must be > 0\n");
        return 1;
    }

    size_t per = (size_t)NCAND * NCH;
    FILE *f = fopen(input, "rb");
    if (!f) { fprintf(stderr, "ERROR: cannot open %s\n", input); return 1; }
    fseek(f, 0, SEEK_END);
    long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);
    int have = (int)(bytes / (long)(per * sizeof(float)));
    if (have < frames) {
        fprintf(stderr, "ERROR: %s holds %d frames, asked for %d\n", input, have, frames);
        return 1;
    }
    float *clip = malloc(per * sizeof(float) * (size_t)frames);
    if (!clip || fread(clip, sizeof(float), per * (size_t)frames, f) != per * (size_t)frames) {
        fprintf(stderr, "ERROR: could not read %d frames from %s\n", frames, input);
        return 1;
    }
    fclose(f);
    make_grid();

    printf("yolox_post-start frames=%d iterations=%d warmup=%d conf=%.3f iou=%.3f\n",
           frames, iterations, warmup, conf, iou);

    Box *work = malloc(sizeof(Box) * NCAND), *out = malloc(sizeof(Box) * NCAND);
    unsigned char *dead = malloc(NCAND);
    double *per_frame = calloc((size_t)frames, sizeof(double));
    double *samples = malloc(sizeof(double) * (size_t)frames * (size_t)iterations);
    int *kept = calloc((size_t)frames, sizeof(int));
    long cand_total = 0;
    double fp = 0.0;
    int ns = 0;

    for (int pass = 0; pass < warmup + iterations; pass++) {
        int timed = pass >= warmup;
        for (int fr = 0; fr < frames; fr++) {
            int cand;
            double t0 = now_us();
            int k = postprocess(clip + per * (size_t)fr, conf, iou, work, dead, out, &cand);
            double dt = now_us() - t0;
            if (!timed) continue;
            per_frame[fr] += dt / iterations;
            samples[ns++] = dt;
            if (pass == warmup) {           /* first timed pass: record the boxes */
                kept[fr] = k;
                cand_total += cand;
                for (int b = 0; b < k; b++)
                    fp += out[b].score * (out[b].x1 + out[b].y1 + out[b].x2 + out[b].y2)
                          + out[b].cls;
                if (fr < dump)
                    for (int b = 0; b < k; b++)
                        printf("det frame=%d cls=%d score=%.3f box=%.1f,%.1f,%.1f,%.1f\n",
                               fr, out[b].cls, out[b].score,
                               out[b].x1, out[b].y1, out[b].x2, out[b].y2);
            }
        }
    }

    double sum = 0;
    for (int i = 0; i < ns; i++) sum += samples[i];
    qsort(samples, (size_t)ns, sizeof(double), by_double);
    long boxes = 0;
    for (int fr = 0; fr < frames; fr++) boxes += kept[fr];

    printf("frame_us=");
    for (int fr = 0; fr < frames; fr++) printf(fr ? ",%.2f" : "%.2f", per_frame[fr]);
    printf("\nframe_boxes=");
    for (int fr = 0; fr < frames; fr++) printf(fr ? ",%d" : "%d", kept[fr]);
    printf("\n");
    printf("mean_us: %.3f\n", sum / ns);
    printf("p50_us: %.3f\n", samples[ns / 2]);
    printf("p99_us: %.3f\n", samples[(int)(0.99 * (ns - 1))]);
    printf("max_us: %.3f\n", samples[ns - 1]);
    printf("boxes_mean: %.3f\n", (double)boxes / frames);
    printf("candidates_mean: %.3f\n", (double)cand_total / frames);
    printf("fingerprint: %.6e\n", fp);
    printf("yolox_post-end frames=%d iterations=%d\n", frames, iterations);
    free(clip); free(work); free(out); free(dead);
    free(per_frame); free(samples); free(kept);
    return 0;
}
