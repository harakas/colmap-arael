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

// The widget's label that reads text (a section title or a row label).
QLabel* LabelWithText(const OptionsWidget& widget, const QString& text) {
  for (QLabel* label : widget.findChildren<QLabel*>()) {
    if (label->text() == text) {
      return label;
    }
  }
  return nullptr;
}

// A row group's rows (its section, spacer, option rows and their labels)
// are shown and hidden at once; the rows around it are not.
TEST(OptionsWidget, RowGroup) {
  EnsureApplication();
  int before = 1;
  int inside = 2;
  bool inside_too = false;
  int after = 3;
  OptionsWidget widget(nullptr);
  QSpinBox* before_box = widget.AddOptionInt(&before, "before");
  QSpinBox* inside_box = nullptr;
  QCheckBox* inside_too_box = nullptr;
  const int group = widget.AddRowGroup([&] {
    widget.AddSpacer();
    widget.AddSection("Group");
    inside_box = widget.AddOptionInt(&inside, "inside");
    inside_too_box = widget.AddOptionBool(&inside_too, "inside_too");
  });
  QSpinBox* after_box = widget.AddOptionInt(&after, "after");
  QLabel* section = LabelWithText(widget, "Group");
  ASSERT_NE(section, nullptr);
  QLabel* inside_label = LabelWithText(widget, "inside");
  ASSERT_NE(inside_label, nullptr);

  widget.SetRowGroupVisible(group, false);
  EXPECT_TRUE(section->isHidden());
  EXPECT_TRUE(inside_label->isHidden());
  EXPECT_TRUE(inside_box->isHidden());
  EXPECT_TRUE(inside_too_box->isHidden());
  EXPECT_FALSE(before_box->isHidden());
  EXPECT_FALSE(after_box->isHidden());

  widget.SetRowGroupVisible(group, true);
  EXPECT_FALSE(section->isHidden());
  EXPECT_FALSE(inside_label->isHidden());
  EXPECT_FALSE(inside_box->isHidden());
  EXPECT_FALSE(inside_too_box->isHidden());
}

#ifdef ARAEL_ENABLED
// Of the row groups given per backend, only the selected backend's are shown:
// at the start, after a choice in the combo box and after the option changes
// and is read back.
TEST(OptionsWidget, RowGroupsOfBackend) {
  EnsureApplication();
  BundleAdjustmentBackend backend = BundleAdjustmentBackend::CERES;
  int ceres_option = 1;
  int arael_option = 2;
  OptionsWidget widget(nullptr);
  QComboBox* combo_box =
      widget.AddOptionBundleAdjustmentBackend(&backend, "backend");
  const int ceres_group = widget.AddRowGroup([&] {
    widget.AddSection("Ceres");
    widget.AddOptionInt(&ceres_option, "ceres_option");
  });
  const int arael_group = widget.AddRowGroup([&] {
    widget.AddSection("arael");
    widget.AddOptionInt(&arael_option, "arael_option");
  });
  widget.ShowRowGroupsOfBackend(
      combo_box,
      {{BundleAdjustmentBackend::CERES, ceres_group},
       {BundleAdjustmentBackend::ARAEL, arael_group}});
  QLabel* ceres = LabelWithText(widget, "Ceres");
  QLabel* arael = LabelWithText(widget, "arael");
  ASSERT_NE(ceres, nullptr);
  ASSERT_NE(arael, nullptr);
  EXPECT_FALSE(ceres->isHidden());
  EXPECT_TRUE(arael->isHidden());

  combo_box->setCurrentIndex(
      combo_box->findData(static_cast<int>(BundleAdjustmentBackend::ARAEL)));
  EXPECT_TRUE(ceres->isHidden());
  EXPECT_FALSE(arael->isHidden());

  backend = BundleAdjustmentBackend::CERES;
  widget.ReadOptions();
  EXPECT_FALSE(ceres->isHidden());
  EXPECT_TRUE(arael->isHidden());
}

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
