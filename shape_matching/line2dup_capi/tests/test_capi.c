/* Smoke test of the C API, written in plain C (checks that the header is C).
 *     test_capi [folder for temporary files]          exit code 0 = OK
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "line2dup_c.h"

static int failures = 0;
#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            printf("FAILED line %d: %s (last error: %s)\n", __LINE__, #cond, l2d_last_error()); \
            ++failures;                                                                \
        }                                                                              \
    } while (0)

#define N 160

/* asymmetric gray part: an L with a square in its corner, on black */
static void make_part(unsigned char *img)
{
    int x, y;
    memset(img, 0, N * N);
    for (y = 0; y < N; ++y)
        for (x = 0; x < N; ++x) {
            int in_l = (y >= 40 && y < 70 && x >= 35 && x < 125) || (x >= 35 && x < 70 && y >= 40 && y < 125);
            int in_sq = x >= 95 && x < 115 && y >= 95 && y < 115;
            if (in_l) img[y * N + x] = 230;
            if (in_sq) img[y * N + x] = 150;
        }
}

/* 90 degrees counter-clockwise on screen */
static void rotate_ccw(const unsigned char *src, unsigned char *dst)
{
    int x, y;
    for (y = 0; y < N; ++y)
        for (x = 0; x < N; ++x)
            dst[y * N + x] = src[x * N + (N - 1 - y)];
}

static void paste(unsigned char *scene, int sw, const unsigned char *part, int x0, int y0)
{
    int y;
    for (y = 0; y < N; ++y)
        memcpy(scene + (y0 + y) * sw + x0, part + y * N, N);
}

int main(int argc, char **argv)
{
    const char *tmp = argc > 1 ? argv[1] : ".";
    char folder[1024];
    unsigned char part[N * N], rotated[N * N];
    unsigned char *scene;
    const int sw = 512, sh = 384;
    l2d_image templ = {0}, img = {0};
    l2d_train_params tp;
    l2d_train_info info;
    l2d_find_params fp;
    l2d_model *m = NULL, *loaded = NULL;
    l2d_result *r = NULL;
    l2d_pose p;
    int32_t sizes[5];
    char name[64];

    printf("line2dup_c %s, API %d\n", l2d_version(), l2d_api_version());
    CHECK(l2d_struct_sizes(sizes, 5) == 5);
    CHECK(sizes[0] == sizeof(l2d_image) && sizes[4] == sizeof(l2d_pose));

    make_part(part);
    rotate_ccw(part, rotated);
    scene = (unsigned char *)calloc((size_t)sw * sh, 1);
    paste(scene, sw, part, 40, 30);        /* center (120, 110), angle 0 */
    paste(scene, sw, rotated, 300, 180);   /* center (380, 260), angle 90 */

    templ.data = part, templ.width = N, templ.height = N, templ.channels = 1;
    img.data = scene, img.width = sw, img.height = sh, img.channels = 1;

    CHECK(l2d_model_create(NULL, 0, 30, 60, 0, &m) == L2D_OK);
    l2d_train_params_default(&tp);
    tp.angle_step = 10;
    tp.num_features = 64;
    CHECK(l2d_model_train(m, "part", &templ, NULL, &tp, &info) == L2D_OK);
    CHECK(info.templates == 36 && info.angles == 36 && info.scales == 1);
    CHECK(l2d_model_class_count(m) == 1);
    CHECK(l2d_model_class_index(m, "part") == 0 && l2d_model_class_index(m, "nope") == -1);
    CHECK(l2d_model_class_name(m, 0, name, sizeof(name)) == 5 && strcmp(name, "part") == 0);
    CHECK(l2d_model_num_templates(m, 0) == 36);

    /* the model keeps its own copy of the template image: the caller's buffer may be
       reused or freed after training (preview / save read the copy) */
    {
        unsigned char *copy = (unsigned char *)malloc(N * N);
        l2d_image t2 = templ;
        l2d_bitmap *pv = NULL;
        l2d_image v;
        int found = 0, x, y;
        memcpy(copy, part, N * N);
        t2.data = copy;
        CHECK(l2d_model_train(m, "copy", &t2, NULL, &tp, NULL) == L2D_OK);
        memset(copy, 0, N * N);
        free(copy);
        CHECK(l2d_model_preview(m, l2d_model_class_index(m, "copy"), 0, 0, &pv) == L2D_OK);
        if (pv && l2d_bitmap_view(pv, &v) == L2D_OK)
            for (y = 0; y < v.height && !found; ++y)
                for (x = 0; x < v.width; ++x)
                    if (v.data[y * v.stride + x * 3] == 230 && v.data[y * v.stride + x * 3 + 2] == 230) {
                        found = 1;
                        break;
                    }
        CHECK(found);
        l2d_bitmap_free(pv);
        CHECK(l2d_model_remove_class(m, "copy") == 1);
    }

    l2d_find_params_default(&fp);
    fp.threshold = 80;
    CHECK(l2d_model_find(m, &img, NULL, &fp, NULL, 0, &r) == L2D_OK);
    CHECK(l2d_result_count(r) == 2);
    if (l2d_result_count(r) == 2) {
        int i;
        for (i = 0; i < 2; ++i) {
            CHECK(l2d_result_get(r, i, &p) == L2D_OK);
            printf("  pose %d: score %.1f center (%.1f, %.1f) angle %.1f scale %.2f\n", i, p.score, p.x, p.y,
                   p.angle, p.scale);
            if (p.x < 250) {
                CHECK(fabs(p.x - 120) <= 4 && fabs(p.y - 110) <= 4);
                CHECK(p.angle <= 10 || p.angle >= 350);
            } else {
                CHECK(fabs(p.x - 380) <= 4 && fabs(p.y - 260) <= 4);
                CHECK(fabs(p.angle - 90) <= 10);
            }
        }
    }
    l2d_result_free(r);

    /* save, load, same results */
    snprintf(folder, sizeof(folder), "%s/test_capi_model", tmp);
    CHECK(l2d_model_save(m, folder) == L2D_OK);
    CHECK(l2d_model_load(folder, &loaded) == L2D_OK);
    if (loaded) {
        l2d_result *r2 = NULL;
        l2d_pose p1, p2;
        CHECK(l2d_model_find(m, &img, NULL, &fp, NULL, 0, &r) == L2D_OK);
        CHECK(l2d_model_find(loaded, &img, NULL, &fp, NULL, 0, &r2) == L2D_OK);
        CHECK(l2d_result_count(r) == l2d_result_count(r2));
        if (l2d_result_count(r) > 0 && l2d_result_count(r) == l2d_result_count(r2)) {
            l2d_result_get(r, 0, &p1);
            l2d_result_get(r2, 0, &p2);
            CHECK(p1.x == p2.x && p1.y == p2.y && p1.angle == p2.angle && p1.score == p2.score);
        }
        l2d_result_free(r);
        l2d_result_free(r2);
    }

    /* errors */
    CHECK(l2d_model_find(m, NULL, NULL, &fp, NULL, 0, &r) == L2D_ERR_ARGUMENT && r == NULL);
    CHECK(strlen(l2d_last_error()) > 0);
    {
        int32_t bad = 5;
        CHECK(l2d_model_find(m, &img, NULL, &fp, &bad, 1, &r) == L2D_ERR_ARGUMENT);
    }
    {
        unsigned char flat[N * N];
        l2d_image f = templ;
        memset(flat, 7, sizeof(flat));
        f.data = flat;
        CHECK(l2d_model_train(m, "flat", &f, NULL, &tp, NULL) == L2D_ERR_NO_FEATURES);
        CHECK(l2d_model_class_count(m) == 1);
    }
    {
        l2d_model *none = m;
        CHECK(l2d_model_load("no/such/folder", &none) == L2D_ERR_FILE && none == NULL);
    }
    CHECK(l2d_model_remove_class(m, "part") == 1 && l2d_model_class_count(m) == 0);

    l2d_model_free(m);
    l2d_model_free(loaded);
    free(scene);
    printf(failures ? "%d check(s) FAILED\n" : "all checks passed\n", failures);
    return failures ? 1 : 0;
}
