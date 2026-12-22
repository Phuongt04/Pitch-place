// C++ port of python_test/line2dup/model.py. Keep the two in step: same
// training canvas, same rounding, same NMS, same files.
#include "shape_model.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <set>
#include <sstream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "json.h"

namespace fs = std::filesystem;
using shape_based_matching::shapeInfo_producer;

namespace l2d
{

static const char *const MODEL_FILE = "model.json";
static const char *const MODEL_FORMAT = "line2dup-shape-model";
static const int MODEL_VERSION = 1;

// ------------------------------------------------------------------------ files

static fs::path upath(const std::string &utf8) { return fs::u8path(utf8); }
static std::string ustr(const fs::path &p) { return p.u8string(); }

std::string read_file(const std::string &path)
{
    std::ifstream f(upath(path), std::ios::binary);
    if (!f)
        throw FileError("cannot open " + path);
    std::ostringstream s;
    s << f.rdbuf();
    if (f.bad())
        throw FileError("cannot read " + path);
    return s.str();
}

void write_file(const std::string &path, const std::string &data)
{
    std::ofstream f(upath(path), std::ios::binary | std::ios::trunc);
    if (!f)
        throw FileError("cannot write " + path);
    f.write(data.data(), std::streamsize(data.size()));
    if (!f)
        throw FileError("cannot write " + path);
}

cv::Mat to_8bit(const cv::Mat &img)
{
    if (img.depth() == CV_8U)
        return img;
    if (img.depth() != CV_16U)
        throw ArgumentError("images must be 8-bit or 16-bit");
    // like numpy (img >> 8): drop the low byte
    cv::Mat out(img.size(), CV_8UC(img.channels()));
    const int n = img.cols * img.channels();
    for (int r = 0; r < img.rows; ++r)
    {
        const uint16_t *s = img.ptr<uint16_t>(r);
        uint8_t *d = out.ptr<uint8_t>(r);
        for (int i = 0; i < n; ++i)
            d[i] = uint8_t(s[i] >> 8);
    }
    return out;
}

cv::Mat read_image(const std::string &path, int flags)
{
    std::string data = read_file(path);
    cv::Mat img;
    if (!data.empty())
        img = cv::imdecode(cv::Mat(1, int(data.size()), CV_8U, data.data()), flags);
    if (img.empty())
        throw FormatError("cannot decode image " + path);
    return to_8bit(img);
}

void write_image(const std::string &path, const cv::Mat &img)
{
    std::string ext = ustr(upath(path).extension());
    std::vector<uchar> buf;
    if (!cv::imencode(ext.empty() ? ".png" : ext, img, buf))
        throw FormatError("cannot encode image " + path);
    write_file(path, std::string(buf.begin(), buf.end()));
}

// ------------------------------------------------------------------------ helpers

/// round(v, 6) as Python does it (correctly rounded, ties to even).
static double round6(double v)
{
    char buf[64];
    auto r = std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::fixed, 6);
    double out = v;
    std::from_chars(buf, r.ptr, out);
    return out;
}

/// lo, lo + step, ... up to hi (inclusive, or exclusive when hi - lo spans `wrap`).
static std::vector<double> range_values(double lo, double hi, double step, double wrap, const char *what)
{
    if (!std::isfinite(lo) || !std::isfinite(hi) || !std::isfinite(step))
        throw ArgumentError(std::string(what) + " range must be finite");
    if (hi == lo)
        return {lo};
    if (step <= 0 || hi < lo)
        throw ArgumentError(cv::format("%s range (%g, %g) with step %g is empty", what, lo, hi, step));
    double n = std::floor((hi - lo) / step + 1e-6) + 1;
    if (n > 1e6)
        throw ArgumentError(cv::format("%s range (%g, %g) with step %g has too many values", what, lo, hi, step));
    std::vector<double> vals;
    for (int i = 0; i < int(n); ++i)
    {
        double v = lo + double(i) * step;
        if (wrap > 0 && hi - lo >= wrap - 1e-6 && !(v < lo + wrap - 1e-6))
            continue;  // 360 is the same pose as 0
        vals.push_back(round6(v));
    }
    return vals;
}

static cv::Mat binarize(const cv::Mat &m)
{
    cv::Mat out;
    cv::compare(m, 0, out, cv::CMP_GT);
    return out;
}

static cv::Mat to_bgr(const cv::Mat &img)
{
    cv::Mat out;
    if (img.channels() == 1)
        cv::cvtColor(img, out, cv::COLOR_GRAY2BGR);
    else if (img.channels() == 4)
        cv::cvtColor(img, out, cv::COLOR_BGRA2BGR);
    else
        out = img.clone();
    return out;
}

// ------------------------------------------------------------------------ Pose

void Pose::matrix(double m[6]) const
{
    const double a = angle * (CV_PI / 180.0);
    const double c = scale * std::cos(a), s = scale * std::sin(a);
    const double ox = width / 2.0, oy = height / 2.0;
    m[0] = c, m[1] = s, m[2] = x - (c * ox + s * oy);
    m[3] = -s, m[4] = c, m[5] = y - (-s * ox + c * oy);
}

void Pose::corners(double out[8]) const
{
    double m[6];
    matrix(m);
    const double pts[4][2] = {{0, 0}, {double(width), 0}, {double(width), double(height)}, {0, double(height)}};
    for (int i = 0; i < 4; ++i)
    {
        out[2 * i] = pts[i][0] * m[0] + pts[i][1] * m[1] + m[2];
        out[2 * i + 1] = pts[i][0] * m[3] + pts[i][1] * m[4] + m[5];
    }
}

// ------------------------------------------------------------------------ ShapeModel

ShapeModel::ShapeModel(std::vector<int> T, double weak_threshold, double strong_threshold, bool gray)
    : T_(std::move(T)), weak_(weak_threshold), strong_(strong_threshold), gray_(gray)
{
    if (T_.empty())
        throw ArgumentError("T needs at least one pyramid level");
    for (int t : T_)
        if (t < 1 || t > 64)
            throw ArgumentError("T values must be in 1..64");
    if (!(weak_ >= 0) || !(strong_ >= 0))
        throw ArgumentError("thresholds must be >= 0");
    det_ = std::make_unique<Detector>(63, T_, float(weak_), float(strong_));
}

int ShapeModel::classIndex(const std::string &id) const
{
    for (size_t i = 0; i < classes_.size(); ++i)
        if (classes_[i].id == id)
            return int(i);
    return -1;
}

int ShapeModel::numTemplates(int ci) const
{
    if (ci < 0 || ci >= int(classes_.size()))
        throw ArgumentError("no class " + std::to_string(ci));
    return int(classes_[ci].poses.size());
}

const line2Dup::Template &ShapeModel::templ(int ci, int tid) const
{
    if (ci < 0 || ci >= int(classes_.size()))
        throw ArgumentError("no class " + std::to_string(ci));
    if (tid < 0 || tid >= int(classes_[ci].poses.size()))
        throw ArgumentError("class '" + classes_[ci].id + "' has no template " + std::to_string(tid));
    return det_->getTemplates(classes_[ci].id, tid)[0];
}

cv::Mat ShapeModel::prepare(const cv::Mat &image, cv::Mat *alpha) const
{
    if (image.empty())
        throw ArgumentError("the image is empty");
    cv::Mat img = to_8bit(image);
    if (img.channels() == 4)
    {
        if (alpha)
            cv::extractChannel(img, *alpha, 3);
        cv::cvtColor(img, img, cv::COLOR_BGRA2BGR);
    }
    else if (img.channels() != 1 && img.channels() != 3)
        throw ArgumentError("images must have 1, 3 or 4 channels");
    if (gray_ && img.channels() == 3)
        cv::cvtColor(img, img, cv::COLOR_BGR2GRAY);
    if (!img.isContinuous())
        img = img.clone();
    return img;
}

cv::Size ShapeModel::computeMinSize(const std::string &id) const
{
    // line2Dup refines each candidate in a window of 16 x 16 steps of T: at every
    // refined pyramid level l the image needs the template size + 16 * T[l] pixels.
    int need_w = 0, need_h = 0;
    const int n = det_->numTemplates(id);
    for (int tid = 0; tid < n; ++tid)
    {
        const std::vector<line2Dup::Template> &levels = det_->getTemplates(id, tid);
        for (size_t l = 0; l + 1 < levels.size(); ++l)
        {
            need_w = std::max(need_w, (levels[l].width + 16 * T_[l]) << l);
            need_h = std::max(need_h, (levels[l].height + 16 * T_[l]) << l);
        }
    }
    return cv::Size(need_w, need_h);
}

TrainInfo ShapeModel::train(const std::string &id, const cv::Mat &image, const cv::Mat &mask, const int *roi,
                            double angle_first, double angle_last, double angle_step, double scale_first,
                            double scale_last, double scale_step, int num_features, bool rotate_features)
{
    const auto t0 = std::chrono::steady_clock::now();
    if (id.empty())
        throw ArgumentError("the class name is empty");
    if (num_features < 1)
        throw ArgumentError("num_features must be >= 1");

    cv::Mat alpha;
    cv::Mat img = prepare(image, &alpha);
    cv::Mat msk;
    if (!mask.empty())
    {
        msk = to_8bit(mask);
        if (msk.channels() == 4)
            cv::extractChannel(msk, msk, 3);
        else if (msk.channels() > 1)
        {
            std::vector<cv::Mat> ch;
            cv::split(msk, ch);
            msk = ch[0];
            for (size_t i = 1; i < ch.size(); ++i)
                msk = cv::max(msk, ch[i]);
        }
        if (msk.size() != img.size())
            throw ArgumentError(cv::format("mask size %dx%d differs from image size %dx%d", msk.cols, msk.rows,
                                           img.cols, img.rows));
    }
    else if (!alpha.empty())
        msk = alpha;  // transparent = background
    if (!msk.empty())
        msk = binarize(msk);

    int roi_v[4] = {0, 0, 0, 0};
    if (roi)
    {
        const int x = roi[0], y = roi[1], w = roi[2], h = roi[3];
        if (w <= 0 || h <= 0 || x < 0 || y < 0 || x > img.cols - w || y > img.rows - h)
            throw ArgumentError(cv::format("roi (%d, %d, %d, %d) is outside the %dx%d image", x, y, w, h, img.cols,
                                           img.rows));
        img = img(cv::Rect(x, y, w, h)).clone();
        if (!msk.empty())
            msk = msk(cv::Rect(x, y, w, h)).clone();
        std::copy(roi, roi + 4, roi_v);
    }
    const int w = img.cols, h = img.rows;
    if (msk.empty())
        msk = cv::Mat(h, w, CV_8U, cv::Scalar(255));
    if (cv::countNonZero(msk) == 0)
        throw ArgumentError("the mask is empty");

    const std::vector<double> angles = range_values(angle_first, angle_last, angle_step, 360.0, "angle");
    const std::vector<double> scales = range_values(scale_first, scale_last, scale_step, 0.0, "scale");
    if (*std::min_element(scales.begin(), scales.end()) <= 0)
        throw ArgumentError("scales must be > 0");

    // Canvas: the ROI centered in a padded image, large enough that every
    // rotated / scaled copy stays inside. Replicated borders add no edges.
    const double smax = std::max(1.0, *std::max_element(scales.begin(), scales.end()));
    const bool rotating = angles.size() > 1 || std::fmod(angles[0], 360.0) != 0;
    double ext_w = std::hypot(double(w), double(h)) * smax, ext_h = ext_w;
    if (!rotating)
        ext_w = w * smax, ext_h = h * smax;
    const int margin = std::max(16, 2 * *std::max_element(T_.begin(), T_.end()));
    const int px = int(std::ceil((ext_w - w) / 2)) + margin;
    const int py = int(std::ceil((ext_h - h) / 2)) + margin;
    cv::Mat canvas, cmask;
    cv::copyMakeBorder(img, canvas, py, py, px, px, cv::BORDER_REPLICATE);
    cv::copyMakeBorder(msk, cmask, py, py, px, px, cv::BORDER_CONSTANT, cv::Scalar(0));
    const cv::Point2f center(float(canvas.cols / 2.0), float(canvas.rows / 2.0));  // = ROI center

    auto rendered = [&](double angle, double scale, cv::Mat &im, cv::Mat &mk) {
        im = shapeInfo_producer::transform(canvas, float(angle), float(scale));
        mk = binarize(shapeInfo_producer::transform(cmask, float(angle), float(scale)));
    };

    // replace the class, keeping its index
    int insert_at = classIndex(id);
    if (insert_at >= 0)
        classes_.erase(classes_.begin() + insert_at);
    else
        insert_at = int(classes_.size());
    det_->removeClass(id);

    std::vector<std::pair<double, double>> poses;
    TrainInfo info;
    try
    {
        for (double s : scales)
        {
            const int scaled = int(std::nearbyint(num_features * s));  // Python round(): ties to even
            const int nf = std::min(8191, std::max(std::min(num_features, 16), scaled));
            const double a0 = angles[0];
            cv::Mat im, mk;
            rendered(a0, s, im, mk);
            const int first = det_->addTemplate(im, id, mk, nf);
            if (first < 0)
            {
                info.failed_scales.push_back(s);
                continue;
            }
            poses.emplace_back(a0, s);
            for (size_t k = 1; k < angles.size(); ++k)
            {
                const double a = angles[k];
                int tid;
                if (rotate_features)
                    tid = det_->addTemplate_rotate(id, first, float(a - a0), center);
                else
                {
                    rendered(a, s, im, mk);
                    tid = det_->addTemplate(im, id, mk, nf);
                }
                if (tid >= 0)
                    poses.emplace_back(a, s);
            }
            if (det_->numTemplates(id) != int(poses.size()))
                throw std::logic_error("template ids out of sync");
        }
    }
    catch (...)
    {
        det_->removeClass(id);
        throw;
    }
    if (poses.empty())
    {
        det_->removeClass(id);
        throw NoFeaturesError("no features found in the template (too small or too little contrast? "
                              "try lower weak/strong thresholds)");
    }

    ClassInfo c;
    c.id = id;
    c.width = w, c.height = h;
    c.canvas_w = canvas.cols, c.canvas_h = canvas.rows;
    c.pad_x = px, c.pad_y = py;
    c.has_roi = roi != nullptr;
    std::copy(roi_v, roi_v + 4, c.roi);
    c.num_features = num_features;
    c.angle_range[0] = angle_first, c.angle_range[1] = angle_last, c.angle_step = angle_step;
    c.scale_range[0] = scale_first, c.scale_range[1] = scale_last, c.scale_step = scale_step;
    c.rotate_features = rotate_features;
    c.poses = std::move(poses);
    c.image = img.clone();  // img may still point into the caller's buffer, which is freed after the call
    c.min_size = computeMinSize(id);
    classes_.insert(classes_.begin() + insert_at, std::move(c));

    info.templates = int(classes_[insert_at].poses.size());
    info.angles = int(angles.size());
    info.scales = int(scales.size());
    info.features = int(det_->getTemplates(id, 0)[0].features.size());
    info.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return info;
}

bool ShapeModel::remove(const std::string &id)
{
    int i = classIndex(id);
    det_->removeClass(id);
    if (i < 0)
        return false;
    classes_.erase(classes_.begin() + i);
    return true;
}

Pose ShapeModel::pose(const line2Dup::Match &m, int ci, int pad) const
{
    const ClassInfo &c = classes_[ci];
    const line2Dup::Template &t = templ(ci, m.template_id);
    Pose p;
    p.class_index = ci;
    p.template_id = m.template_id;
    p.score = m.similarity;
    p.x = m.x - t.tl_x + c.canvas_w / 2.0 - pad;
    p.y = m.y - t.tl_y + c.canvas_h / 2.0 - pad;
    p.angle = c.poses[m.template_id].first;
    p.scale = c.poses[m.template_id].second;
    p.width = c.width;
    p.height = c.height;
    return p;
}

std::vector<Pose> ShapeModel::find(const cv::Mat &image, double threshold, const std::vector<int> &class_indices,
                                   double iou, int max_results, int pad, const cv::Mat &mask) const
{
    if (!std::isfinite(threshold) || std::isnan(iou))
        throw ArgumentError("threshold and iou must be numbers");
    if (pad < 0 || max_results < 0)
        throw ArgumentError("pad and max_results must be >= 0");
    std::vector<int> idx = class_indices;
    if (idx.empty())
    {
        idx.resize(classes_.size());
        std::iota(idx.begin(), idx.end(), 0);
    }
    for (int ci : idx)
        if (ci < 0 || ci >= int(classes_.size()))
            throw ArgumentError("no class " + std::to_string(ci));

    cv::Mat img = prepare(image, nullptr);
    cv::Mat msk;
    if (!mask.empty())
    {
        msk = to_8bit(mask);
        if (msk.channels() != 1)
            throw ArgumentError("the search mask must have 1 channel");
        if (msk.size() != img.size())
            throw ArgumentError("mask size differs from image size");
        msk = binarize(msk);
    }
    if (idx.empty())
        return {};

    if (pad > 0)
    {
        cv::copyMakeBorder(img, img, pad, pad, pad, pad, cv::BORDER_REPLICATE);
        if (!msk.empty())
            cv::copyMakeBorder(msk, msk, pad, pad, pad, pad, cv::BORDER_CONSTANT, cv::Scalar(255));
    }

    // bottom/right padding (coordinates unchanged): small images, then multiples of T
    int need_w = img.cols, need_h = img.rows;
    std::vector<std::string> ids;
    for (int ci : idx)
    {
        ids.push_back(classes_[ci].id);
        need_w = std::max(need_w, classes_[ci].min_size.width);
        need_h = std::max(need_h, classes_[ci].min_size.height);
    }
    const int mult = det_->requiredMultiple();
    need_w += (mult - need_w % mult) % mult;
    need_h += (mult - need_h % mult) % mult;
    if (need_w != img.cols || need_h != img.rows)
    {
        // replicate == numpy "edge" padding of the Python version
        const int bottom = need_h - img.rows, right = need_w - img.cols;
        cv::copyMakeBorder(img, img, 0, bottom, 0, right, cv::BORDER_REPLICATE);
        if (!msk.empty())
            cv::copyMakeBorder(msk, msk, 0, bottom, 0, right, cv::BORDER_REPLICATE);
    }

    const std::vector<line2Dup::Match> matches = det_->match(img, float(threshold), ids, msk);

    std::vector<size_t> keep;
    if (iou < 1.0)
    {
        // greedy non-maximum suppression on the template boxes (python: utils.nms_matches)
        const size_t n = matches.size();
        std::vector<double> x1(n), y1(n), x2(n), y2(n), area(n);
        for (size_t i = 0; i < n; ++i)
        {
            const line2Dup::Template &t = det_->getTemplates(matches[i].class_id, matches[i].template_id)[0];
            x1[i] = matches[i].x, y1[i] = matches[i].y;
            x2[i] = x1[i] + t.width, y2[i] = y1[i] + t.height;
            area[i] = double(t.width) * double(t.height);
        }
        std::vector<size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(),
                         [&](size_t a, size_t b) { return matches[a].similarity > matches[b].similarity; });
        while (!order.empty())
        {
            const size_t i = order[0];
            keep.push_back(i);
            if (max_results && int(keep.size()) >= max_results)
                break;
            std::vector<size_t> rest;
            for (size_t k = 1; k < order.size(); ++k)
            {
                const size_t j = order[k];
                const double iw = std::max(0.0, std::min(x2[i], x2[j]) - std::max(x1[i], x1[j]));
                const double ih = std::max(0.0, std::min(y2[i], y2[j]) - std::max(y1[i], y1[j]));
                const double inter = iw * ih, uni = area[i] + area[j] - inter;
                const double o = uni > 0 ? inter / std::max(uni, 1e-12) : 0.0;
                if (o <= iou)
                    rest.push_back(j);
            }
            order.swap(rest);
        }
    }
    else
    {
        const size_t n = max_results ? std::min(matches.size(), size_t(max_results)) : matches.size();
        for (size_t i = 0; i < n; ++i)
            keep.push_back(i);
    }

    std::vector<Pose> out;
    out.reserve(keep.size());
    for (size_t i : keep)
        out.push_back(pose(matches[i], classIndex(matches[i].class_id), pad));
    return out;
}

// ------------------------------------------------------------------------ drawing

static cv::Scalar class_color(int i)
{
    static const cv::Scalar palette[] = {{255, 180, 60}, {60, 220, 255}, {120, 255, 120}, {255, 120, 255},
                                         {80, 160, 255}, {255, 255, 100}, {160, 120, 255}, {100, 255, 210}};
    return palette[(i < 0 ? 0 : i) % 8];
}

static void round_points(const double c[8], std::vector<cv::Point> &pts)
{
    pts.clear();
    for (int k = 0; k < 4; ++k)
        pts.emplace_back(int(std::nearbyint(c[2 * k])), int(std::nearbyint(c[2 * k + 1])));
}

cv::Mat ShapeModel::draw(const cv::Mat &image, const std::vector<Pose> &poses, int thickness) const
{
    if (image.empty())
        throw ArgumentError("the image is empty");
    cv::Mat vis = to_bgr(to_8bit(image));
    std::vector<cv::Point> pts;
    for (const Pose &p : poses)
    {
        const line2Dup::Template &t = templ(p.class_index, p.template_id);  // validates the pose
        const ClassInfo &c = classes_[p.class_index];
        const cv::Scalar color = class_color(p.class_index);
        const int ox = int(std::nearbyint(p.x - c.canvas_w / 2.0)) + t.tl_x;
        const int oy = int(std::nearbyint(p.y - c.canvas_h / 2.0)) + t.tl_y;
        for (const line2Dup::Feature &f : t.features)
            cv::circle(vis, cv::Point(f.x + ox, f.y + oy), 2, color, -1);
        double box[8];
        p.corners(box);
        round_points(box, pts);
        cv::polylines(vis, pts, true, color, thickness, cv::LINE_AA);
        cv::drawMarker(vis, cv::Point(int(std::nearbyint(p.x)), int(std::nearbyint(p.y))), color, cv::MARKER_CROSS,
                       16, thickness);
        const std::string label = cv::format("%s %.0f %.1fdeg x%.2f", c.id.c_str(), p.score, p.angle, p.scale);
        const double min_x = std::min({box[0], box[2], box[4], box[6]});
        const double min_y = std::min({box[1], box[3], box[5], box[7]});
        const cv::Point org(int(min_x), std::max(14, int(min_y) - 6));
        cv::putText(vis, label, org, cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
        cv::putText(vis, label, org, cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv::LINE_AA);
    }
    return vis;
}

cv::Mat ShapeModel::preview(int ci, int tid, bool crop) const
{
    const line2Dup::Template &t = templ(ci, tid);
    const ClassInfo &c = classes_[ci];
    if (c.image.empty())
        throw ArgumentError("the template image of '" + c.id + "' is not available");
    const double angle = c.poses[tid].first, scale = c.poses[tid].second;
    cv::Mat canvas;
    cv::copyMakeBorder(c.image, canvas, c.pad_y, c.pad_y, c.pad_x, c.pad_x, cv::BORDER_REPLICATE);
    canvas = shapeInfo_producer::transform(canvas, float(angle), float(scale));
    cv::Mat vis = to_bgr(canvas);
    for (const line2Dup::Feature &f : t.features)
        cv::circle(vis, cv::Point(f.x + t.tl_x, f.y + t.tl_y), 2, cv::Scalar(0, 0, 255), -1);
    Pose p;
    p.x = c.canvas_w / 2.0, p.y = c.canvas_h / 2.0, p.angle = angle, p.scale = scale;
    p.width = c.width, p.height = c.height;
    double box[8];
    p.corners(box);
    std::vector<cv::Point> pts;
    round_points(box, pts);
    cv::polylines(vis, pts, true, cv::Scalar(0, 255, 0), 1);
    if (crop)  // keep the ROI box plus a margin
    {
        const double bx0 = std::min({box[0], box[2], box[4], box[6]}), bx1 = std::max({box[0], box[2], box[4], box[6]});
        const double by0 = std::min({box[1], box[3], box[5], box[7]}), by1 = std::max({box[1], box[3], box[5], box[7]});
        const int m = std::max(8, int(0.1 * std::max(bx1 - bx0, by1 - by0)));
        const int x0 = std::max(int(std::floor(bx0)) - m, 0), y0 = std::max(int(std::floor(by0)) - m, 0);
        const int x1 = std::min(int(std::ceil(bx1)) + m + 1, vis.cols), y1 = std::min(int(std::ceil(by1)) + m + 1, vis.rows);
        if (x1 > x0 && y1 > y0)
            vis = vis(cv::Rect(x0, y0, x1 - x0, y1 - y0)).clone();
    }
    return vis;
}

// ------------------------------------------------------------------------ save / load

/// File name stem for a class id, like the Python version: [A-Za-z0-9_-] kept.
static std::string class_stem(const std::string &id)
{
    std::string s;
    bool in_run = false;
    for (unsigned char ch : id)
    {
        const bool ok = std::isalnum(ch) && ch < 128 ? true : (ch == '_' || ch == '-');
        if (ok)
            s += char(ch), in_run = false;
        else if (!in_run)
            s += '_', in_run = true;
    }
    const size_t b = s.find_first_not_of('_'), e = s.find_last_not_of('_');
    s = b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
    return s.empty() ? "class" : s;
}

static std::string lower(std::string s)
{
    for (char &c : s)
        c = char(std::tolower((unsigned char)c));
    return s;
}

void ShapeModel::save(const std::string &folder) const
{
    const fs::path dir = upath(folder);
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec || !fs::is_directory(dir))
        throw FileError("cannot create folder " + folder);

    std::ostringstream js;
    js << "{\n \"format\": " << json_string(MODEL_FORMAT) << ",\n \"version\": " << MODEL_VERSION << ",\n \"T\": [";
    for (size_t i = 0; i < T_.size(); ++i)
        js << (i ? ", " : "") << T_[i];
    js << "],\n \"weak_threshold\": " << json_number(weak_) << ",\n \"strong_threshold\": " << json_number(strong_)
       << ",\n \"gray\": " << (gray_ ? "true" : "false") << ",\n \"classes\": {";

    std::set<std::string> used;
    for (size_t ci = 0; ci < classes_.size(); ++ci)
    {
        const ClassInfo &c = classes_[ci];
        std::string base = class_stem(c.id), stem = base;
        for (int n = 2; used.count(lower(stem)); ++n)
            stem = base + "_" + std::to_string(n);
        used.insert(lower(stem));

        cv::FileStorage yaml(".yaml", cv::FileStorage::WRITE | cv::FileStorage::MEMORY);
        det_->writeClass(c.id, yaml);
        write_file(ustr(dir / upath(stem + ".yaml")), yaml.releaseAndGetString());
        if (!c.image.empty())
        {
            write_image(ustr(dir / upath(stem + "_template.png")), c.image);
            write_image(ustr(dir / upath(stem + "_features.png")), preview(int(ci), 0, false));
        }

        auto pair = [](double a, double b) { return "[" + json_number(a) + ", " + json_number(b) + "]"; };
        js << (ci ? ",\n  " : "\n  ") << json_string(c.id) << ": {\n"
           << "   \"size\": [" << c.width << ", " << c.height << "],\n"
           << "   \"canvas\": [" << c.canvas_w << ", " << c.canvas_h << "],\n"
           << "   \"pad\": [" << c.pad_x << ", " << c.pad_y << "],\n"
           << "   \"roi\": ";
        if (c.has_roi)
            js << "[" << c.roi[0] << ", " << c.roi[1] << ", " << c.roi[2] << ", " << c.roi[3] << "]";
        else
            js << "null";
        js << ",\n   \"num_features\": " << c.num_features << ",\n"
           << "   \"angle_range\": " << pair(c.angle_range[0], c.angle_range[1]) << ",\n"
           << "   \"angle_step\": " << json_number(c.angle_step) << ",\n"
           << "   \"scale_range\": " << pair(c.scale_range[0], c.scale_range[1]) << ",\n"
           << "   \"scale_step\": " << json_number(c.scale_step) << ",\n"
           << "   \"rotate_features\": " << (c.rotate_features ? "true" : "false") << ",\n"
           << "   \"poses\": [";
        for (size_t k = 0; k < c.poses.size(); ++k)
            js << (k ? ",\n    " : "\n    ") << pair(c.poses[k].first, c.poses[k].second);
        js << "\n   ],\n   \"templates_file\": " << json_string(stem + ".yaml");
        if (!c.image.empty())
            js << ",\n   \"image_file\": " << json_string(stem + "_template.png");
        js << "\n  }";
    }
    js << (classes_.empty() ? "}\n}\n" : "\n }\n}\n");
    write_file(ustr(dir / MODEL_FILE), js.str());
}

static fs::path file_in(const fs::path &dir, const std::string &name)
{
    const fs::path p = upath(name);
    if (name.empty() || p.has_parent_path() || p.is_absolute())
        throw FormatError("bad file name in model.json: " + name);
    return dir / p;
}

std::unique_ptr<ShapeModel> ShapeModel::load(const std::string &folder)
{
    const fs::path dir = upath(folder);
    const fs::path path = dir / MODEL_FILE;
    std::error_code ec;
    if (!fs::exists(path, ec))
        throw FileError(ustr(path) + " not found (train a model first)");
    try
    {
        const Json meta = JsonParser::parse(read_file(ustr(path)));
        const Json *format = meta.find("format");
        if (meta.type != Json::Object || !format || format->type != Json::String || format->str != MODEL_FORMAT)
            throw FormatError(ustr(path) + " is not a line2dup shape model");
        if (const Json *v = meta.find("version"))
            if (v->integer() > MODEL_VERSION)
                throw FormatError(ustr(path) + " was written by a newer version (format " +
                                  std::to_string(v->integer()) + ")");
        std::vector<int> T;
        for (const Json &t : meta.at("T").array())
            T.push_back(t.integer());
        const Json *gray = meta.find("gray");
        auto model = std::make_unique<ShapeModel>(T, meta.at("weak_threshold").num(),
                                                  meta.at("strong_threshold").num(),
                                                  gray && gray->type != Json::Null && gray->flag());
        const Json &classes = meta.at("classes");
        if (classes.type != Json::Object)
            throw JsonError("\"classes\" must be an object");
        for (const auto &entry : classes.fields)
        {
            const std::string &id = entry.first;
            const Json &c = entry.second;
            if (id.empty() || model->det_->hasClass(id))
                throw FormatError("class '" + id + "' is empty or listed twice");
            const std::string text = read_file(ustr(file_in(dir, c.at("templates_file").text())));
            cv::FileStorage yaml(text, cv::FileStorage::READ | cv::FileStorage::MEMORY);
            if (!yaml.isOpened())
                throw FormatError("templates of '" + id + "': not a template YAML file");
            model->det_->readClass(yaml.root(), id);

            ClassInfo ci;
            ci.id = id;
            for (const Json &p : c.at("poses").array())
            {
                const auto &v = p.array(2);
                ci.poses.emplace_back(v[0].num(), v[1].num());
            }
            const int n = model->det_->numTemplates(id);
            if (n != int(ci.poses.size()) || n == 0)
                throw FormatError(cv::format("%s: %d templates but %d poses", id.c_str(), n, int(ci.poses.size())));
            const auto &size = c.at("size").array(2), &canvas = c.at("canvas").array(2), &pad = c.at("pad").array(2);
            ci.width = size[0].integer(), ci.height = size[1].integer();
            ci.canvas_w = canvas[0].integer(), ci.canvas_h = canvas[1].integer();
            ci.pad_x = pad[0].integer(), ci.pad_y = pad[1].integer();
            if (ci.width <= 0 || ci.height <= 0 || ci.canvas_w <= 0 || ci.canvas_h <= 0)
                throw FormatError("class '" + id + "': bad size");
            if (const Json *r = c.find("roi"); r && r->type != Json::Null)
            {
                const auto &v = r->array(4);
                ci.has_roi = true;
                for (int k = 0; k < 4; ++k)
                    ci.roi[k] = v[k].integer();
            }
            if (const Json *v = c.find("num_features"))
                ci.num_features = v->integer();
            if (const Json *v = c.find("angle_range"))
                ci.angle_range[0] = v->array(2)[0].num(), ci.angle_range[1] = v->items[1].num();
            if (const Json *v = c.find("angle_step"))
                ci.angle_step = v->num();
            if (const Json *v = c.find("scale_range"))
                ci.scale_range[0] = v->array(2)[0].num(), ci.scale_range[1] = v->items[1].num();
            if (const Json *v = c.find("scale_step"))
                ci.scale_step = v->num();
            if (const Json *v = c.find("rotate_features"))
                ci.rotate_features = v->flag();
            if (const Json *v = c.find("image_file"); v && v->type == Json::String)
            {
                const fs::path img = file_in(dir, v->str);
                if (fs::exists(img, ec))
                    ci.image = model->prepare(read_image(ustr(img), cv::IMREAD_UNCHANGED), nullptr);
            }
            ci.min_size = model->computeMinSize(id);
            model->classes_.push_back(std::move(ci));
        }
        return model;
    }
    catch (const JsonError &e)
    {
        throw FormatError(ustr(path) + ": " + e.what());
    }
}

}  // namespace l2d
