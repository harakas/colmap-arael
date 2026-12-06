// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/ui/options_widget.h"

#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/estimators/bundle_adjustment_arael.h"

#include <gtest/gtest.h>

namespace colmap {
namespace {

// The process's QApplication, on Qt's offscreen platform: a widget needs an
// application, and the tests need no display.
void EnsureApplication() {
  static int argc = 1;
  static char name[] = "options_widget_test";
  static char* argv[] = {name, nullptr};
  static const QApplication* app = [] {
    qputenv("QT_QPA_PLATFORM", "offscreen");
    return new QApplication(argc, argv);
  }();
  (void)app;
}

// The backend selector lists the backends built in, shows the option's
// backend and writes a choice back.
TEST(OptionsWidget, BundleAdjustmentBackend) {
  EnsureApplication();
  BundleAdjustmentBackend backend = BundleAdjustmentBackend::CERES;
  OptionsWidget widget(nullptr);
  QComboBox* combo_box =
      widget.AddOptionBundleAdjustmentBackend(&backend, "backend");
  ASSERT_GE(combo_box->count(), 1);
  EXPECT_EQ(combo_box->currentData().toInt(),
            static_cast<int>(BundleAdjustmentBackend::CERES));
  for (int i = 0; i < combo_box->count(); ++i) {
    combo_box->setCurrentIndex(i);
    widget.WriteOptions();
    EXPECT_EQ(static_cast<int>(backend), combo_box->itemData(i).toInt());
  }
  backend = BundleAdjustmentBackend::CERES;
  widget.ReadOptions();
  EXPECT_EQ(combo_box->currentData().toInt(),
            static_cast<int>(BundleAdjustmentBackend::CERES));
}

#ifdef ARAEL_ENABLED
// The GPU selector lists the host, AUTO and the machine's GPUs, shows the
// options' choice and writes a choice back: the runtime and, for a GPU by
// name, its index.
TEST(OptionsWidget, AraelGpu) {
  EnsureApplication();
  AraelGpu gpu = AraelGpu::NONE;
  int gpu_index = 0;
  OptionsWidget widget(nullptr);
  QComboBox* combo_box = widget.AddOptionAraelGpu(&gpu, &gpu_index, "gpu");
  const std::vector<AraelGpuDevice>& devices = AraelAvailableGpus();
  ASSERT_EQ(combo_box->count(), 2 + static_cast<int>(devices.size()));
  EXPECT_EQ(combo_box->currentIndex(), 0);

  combo_box->setCurrentIndex(1);
  widget.WriteOptions();
  EXPECT_EQ(gpu, AraelGpu::AUTO);
  for (size_t i = 0; i < devices.size(); ++i) {
    combo_box->setCurrentIndex(2 + static_cast<int>(i));
    widget.WriteOptions();
    EXPECT_EQ(gpu, devices[i].gpu);
    EXPECT_EQ(gpu_index, devices[i].index);
    EXPECT_NE(combo_box->currentText().toStdString().find(devices[i].name),
              std::string::npos);
  }

  // AUTO and NONE name no GPU: the index does not matter
  gpu = AraelGpu::AUTO;
  gpu_index = 7;
  widget.ReadOptions();
  EXPECT_EQ(combo_box->currentIndex(), 1);
  widget.WriteOptions();
  EXPECT_EQ(gpu_index, 7);
  gpu = AraelGpu::NONE;
  widget.ReadOptions();
  EXPECT_EQ(combo_box->currentIndex(), 0);

  // a GPU that is not in the list has no selection and stays as it is
  gpu = AraelGpu::CPU;
  gpu_index = 3;
  widget.ReadOptions();
  EXPECT_EQ(combo_box->currentIndex(), -1);
  widget.WriteOptions();
  EXPECT_EQ(gpu, AraelGpu::CPU);
  EXPECT_EQ(gpu_index, 3);
}
#endif

}  // namespace
}  // namespace colmap
