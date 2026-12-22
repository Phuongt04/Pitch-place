// C++ port of python_test/line2dup/model.py (ShapeModel): train a template at
// several angles / scales, find it and report center, angle and scale. Same
// algorithm, same results and same model folder format as the Python version.
#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "line2Dup.h"

namespace l2d
{

// error kinds, mapped to the C status codes
struct ArgumentError : std::invalid_argument { using std::invalid_argument::invalid_argument; };
struct FileError : std::runtime_error { using std::runtime_error::runtime_error; };
struct FormatError : std::runtime_error { using std::runtime_error::runtime_error; };
struct NoFeaturesError : std::runtime_error { using std::runtime_error::runtime_error; };

/// Detector with access to its class table.
class Detector : public line2Dup::Detector
{
public:
    using line2Dup::Detector::Detector;
    bool hasClass(const std::string &id) const { return class_templates.count(id) > 0; }
    bool removeClass(const std::string &id) { return class_templates.erase(id) > 0; }
    int requiredMultiple() const
    {
        int m = 1;
        for (int l = 0; l < pyramid_levels; ++l)
            m = std::max(m, T_at_level[l] << l);
        return m;
    }
};

struct ClassInfo
{
    std::string id;
    int width = 0, height = 0;            // template (ROI) size
    int canvas_w = 0, canvas_h = 0;       // padded training image
    int pad_x = 0, pad_y = 0;
    bool has_roi = false;
    int roi[4] = {0, 0, 0, 0};
    int num_features = 0;
    double angle_range[2] = {0, 0}, angle_step = 1;
    double scale_range[2] = {1, 1}, scale_step = 0.1;
    bool rotate_features = true;
    std::vector<std::pair<double, double>> poses;  // (angle, scale) of each template id
    cv::Mat image;                                 // template ROI (for preview / save), may be empty
    cv::Size min_size;                             // smallest image giving exact scores
};

struct TrainInfo
{
    int templates = 0, angles = 0, scales = 0, features = 0;
    std::vector<double> failed_scales;
    double seconds = 0;
};

struct Pose
{
    int class_index = -1;
    int template_id = -1;
    double score = 0, x = 0, y = 0, angle = 0, scale = 1;
    int width = 0, height = 0;

    /// 2x3 affine matrix from template (ROI) pixel coordinates to the image.
    void matrix(double m[6]) const;
    /// Corners (0,0) (w,0) (w,h) (0,h) mapped into the image: x0 y0 ... x3 y3.
    void corners(double out[8]) const;
};

class ShapeModel
{
public:
    explicit ShapeModel(std::vector<int> T = {4, 8}, double weak_threshold = 30.0,
                        double strong_threshold = 60.0, bool gray = false);

    const std::vector<int> &T() const { return T_; }
    double weakThreshold() const { return weak_; }
    double strongThreshold() const { return strong_; }
    bool gray() const { return gray_; }

    const std::vector<ClassInfo> &classes() const { return classes_; }
    int classIndex(const std::string &id) const;  // -1 if none
    int numTemplates(int class_index) const;
    int numFeatures(int class_index, int template_id) const { return int(templ(class_index, template_id).features.size()); }

    /// See l2d_model_train. roi = {x, y, w, h} or nullptr; mask may be empty.
    TrainInfo train(const std::string &id, const cv::Mat &image, const cv::Mat &mask, const int *roi,
                    double angle_first, double angle_last, double angle_step, double scale_first,
                    double scale_last, double scale_step, int num_features, bool rotate_features);
    bool remove(const std::string &id);

    /// class_indices empty = all classes.
    std::vector<Pose> find(const cv::Mat &image, double threshold, const std::vector<int> &class_indices,
                           double iou, int max_results, int pad, const cv::Mat &mask) const;

    cv::Mat draw(const cv::Mat &image, const std::vector<Pose> &poses, int thickness = 2) const;
    cv::Mat preview(int class_index, int template_id, bool crop) const;

    void save(const std::string &folder_utf8) const;
    static std::unique_ptr<ShapeModel> load(const std::string &folder_utf8);

private:
    std::vector<int> T_;
    double weak_, strong_;
    bool gray_;
    std::unique_ptr<Detector> det_;
    std::vector<ClassInfo> classes_;

    cv::Mat prepare(const cv::Mat &image, cv::Mat *alpha) const;
    cv::Size computeMinSize(const std::string &id) const;
    const line2Dup::Template &templ(int class_index, int template_id) const;
    Pose pose(const line2Dup::Match &m, int class_index, int pad) const;
};

// file helpers (UTF-8 paths)
std::string read_file(const std::string &path_utf8);
void write_file(const std::string &path_utf8, const std::string &data);
cv::Mat read_image(const std::string &path_utf8, int flags);
void write_image(const std::string &path_utf8, const cv::Mat &img);
cv::Mat to_8bit(const cv::Mat &img);

}  // namespace l2d
