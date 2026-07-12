#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <Eigen/Dense>

namespace py = pybind11;

// 
double rotation_diff(const Eigen::Matrix3d& R1, const Eigen::Matrix3d& R2) {
    Eigen::Matrix3d R = R1.transpose() * R2;
    double trace = R.trace();
    double angle = std::acos(std::min(std::max((trace - 1.0) / 2.0, -1.0), 1.0));
    return angle;
}

py::array_t<float> grasp_nms(py::array_t<float> grasps,
                              float translation_thresh = 0.03,
                              float rotation_thresh = M_PI * 30.0f / 180.0f) {
    auto buf = grasps.request();
    if (buf.ndim != 2 || buf.shape[1] != 17)
        throw std::runtime_error("Input must be a Nx17 float array");

    int N = buf.shape[0];
    float* ptr = static_cast<float*>(buf.ptr);

    // 
    std::vector<int> indices(N);
    for (int i = 0; i < N; ++i) indices[i] = i;

    std::sort(indices.begin(), indices.end(), [&](int a, int b) {
        return ptr[a * 17 + 0] > ptr[b * 17 + 0];
    });

    std::vector<bool> suppressed(N, false);
    std::vector<int> keep;

    for (int i = 0; i < N; ++i) {
        int idx_i = indices[i];
        if (suppressed[idx_i]) continue;

        keep.push_back(idx_i);

        Eigen::Matrix3d Ri;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                Ri(r, c) = ptr[idx_i * 17 + 4 + r * 3 + c];

        Eigen::Vector3d ti(ptr[idx_i * 17 + 13], ptr[idx_i * 17 + 14], ptr[idx_i * 17 + 15]);

        for (int j = i + 1; j < N; ++j) {
            int idx_j = indices[j];
            if (suppressed[idx_j]) continue;

            Eigen::Matrix3d Rj;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    Rj(r, c) = ptr[idx_j * 17 + 4 + r * 3 + c];

            Eigen::Vector3d tj(ptr[idx_j * 17 + 13], ptr[idx_j * 17 + 14], ptr[idx_j * 17 + 15]);

            double dist = (ti - tj).norm();
            if (dist > translation_thresh)
                continue;

            double angle = rotation_diff(Ri, Rj);
            if (angle < rotation_thresh)
                suppressed[idx_j] = true;
        }
    }

    // 
    auto result = py::array_t<float>({(int)keep.size(), 17});
    auto r = result.mutable_unchecked<2>();

    for (size_t i = 0; i < keep.size(); ++i)
        for (int j = 0; j < 17; ++j)
            r(i, j) = ptr[keep[i] * 17 + j];

    return result;
}


PYBIND11_MODULE(grasp_nms_cpp, m) {
    m.def("grasp_nms", &grasp_nms, py::arg("grasps"),
          py::arg("translation_thresh") = 0.03f,
          py::arg("rotation_thresh") = float(M_PI * 30.0 / 180.0),
          "Grasp NMS by score, translation and rotation threshold");
}
