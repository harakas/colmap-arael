// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/ui/options_widget.h"

#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/estimators/bundle_adjustment_arael.h"

#include <limits>
#include <sstream>
#include <string>

namespace colmap {
namespace {

// Maps the stored "unlimited" sentinel (INT_MAX) to the displayed value -1.
int UnlimitedOptionToSpinbox(int option, int max) {
  return option >= max ? -1 : option;
}

// Maps the displayed value -1 back to the stored "unlimited" sentinel
// (INT_MAX).
int UnlimitedSpinboxToOption(int value) {
  return value < 0 ? std::numeric_limits<int>::max() : value;
}

#ifdef ARAEL_ENABLED
// Whether a choice names a GPU by runtime and index; NONE and AUTO do not.
bool IsAraelGpuByName(const AraelGpu gpu) {
  return gpu != AraelGpu::NONE && gpu != AraelGpu::AUTO;
}

// A GPU choice as a combo box item's data: the runtime and the index.
QVariant AraelGpuItem(const AraelGpu gpu, const int gpu_index) {
  return QPoint(static_cast<int>(gpu), IsAraelGpuByName(gpu) ? gpu_index : 0);
}

std::string AraelGpuDeviceText(const AraelGpuDevice& device) {
  std::ostringstream text;
  text << device.gpu << " " << device.index << ": " << device.name;
  if (device.integrated) {
    text << " (integrated)";
  }
  return text.str();
}
#endif

}  // namespace

OptionsWidget::OptionsWidget(QWidget* parent) : QWidget(parent) {
  QFont font;
  font.setPointSize(10);
  setFont(font);

  grid_layout_ = new QGridLayout(this);
  grid_layout_->setVerticalSpacing(3);
  grid_layout_->setAlignment(Qt::AlignTop);
  setLayout(grid_layout_);
}

QLabel* OptionsWidget::CreateRowLabel(const std::string& label_text) {
  QLabel* label = new QLabel(tr(label_text.c_str()), this);
  label->setFont(font());
  label->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
  return label;
}

void OptionsWidget::AddOptionRow(const std::string& label_text,
                                 QWidget* widget,
                                 void* option) {
  QLabel* label = CreateRowLabel(label_text);
  const int row = grid_layout_->rowCount();
  grid_layout_->addWidget(label, row, 0);

  widget->setFont(font());
  grid_layout_->addWidget(widget, row, 1);

  option_rows_.emplace(option, std::make_pair(label, widget));
  widget_rows_.emplace(widget, std::make_pair(label, widget));
}

void OptionsWidget::AddWidgetRow(const std::string& label_text,
                                 QWidget* widget) {
  QLabel* label = CreateRowLabel(label_text);
  const int row = grid_layout_->rowCount();
  grid_layout_->addWidget(label, row, 0);

  widget->setFont(font());
  grid_layout_->addWidget(widget, row, 1);

  widget_rows_.emplace(widget, std::make_pair(label, widget));
}

void OptionsWidget::AddLayoutRow(const std::string& label_text,
                                 QLayout* layout) {
  QLabel* label = CreateRowLabel(label_text);
  const int row = grid_layout_->rowCount();
  grid_layout_->addWidget(label, row, 0);

  QWidget* layout_widget = new QWidget(this);
  layout_widget->setLayout(layout);
  layout->setContentsMargins(0, 0, 0, 0);

  grid_layout_->addWidget(layout_widget, row, 1);

  layout_rows_.emplace(layout, std::make_pair(label, layout_widget));
}

QSpinBox* OptionsWidget::AddOptionInt(int* option,
                                      const std::string& label_text,
                                      const int min,
                                      const int max) {
  QSpinBox* spinbox = new QSpinBox(this);
  spinbox->setMinimum(min);
  spinbox->setMaximum(max);
  spinbox->setValue(*option);

  AddOptionRow(label_text, spinbox, option);

  options_int_.emplace_back(spinbox, option);

  return spinbox;
}

QSpinBox* OptionsWidget::AddOptionIntUnlimited(int* option,
                                               const std::string& label_text,
                                               const int max) {
  QSpinBox* spinbox = new QSpinBox(this);
  spinbox->setMinimum(-1);
  spinbox->setMaximum(max);
  spinbox->setSpecialValueText(tr("unlimited"));
  spinbox->setValue(UnlimitedOptionToSpinbox(*option, max));

  AddOptionRow(label_text, spinbox, option);

  options_int_unlimited_.emplace_back(spinbox, option);

  return spinbox;
}

QDoubleSpinBox* OptionsWidget::AddOptionDouble(double* option,
                                               const std::string& label_text,
                                               const double min,
                                               const double max,
                                               const double step,
                                               const int decimals) {
  QDoubleSpinBox* spinbox = new QDoubleSpinBox(this);
  spinbox->setMinimum(min);
  spinbox->setMaximum(max);
  spinbox->setSingleStep(step);
  spinbox->setDecimals(decimals);
  spinbox->setValue(*option);

  AddOptionRow(label_text, spinbox, option);

  options_double_.emplace_back(spinbox, option);

  return spinbox;
}

QDoubleSpinBox* OptionsWidget::AddOptionDoubleLog(double* option,
                                                  const std::string& label_text,
                                                  const double min,
                                                  const double max,
                                                  const double step,
                                                  const int decimals) {
  QDoubleSpinBox* spinbox = new QDoubleSpinBox(this);
  spinbox->setMinimum(min);
  spinbox->setMaximum(max);
  spinbox->setSingleStep(step);
  spinbox->setDecimals(decimals);
  spinbox->setValue(*option);

  AddOptionRow(label_text, spinbox, option);

  options_double_log_.emplace_back(spinbox, option);

  return spinbox;
}

QCheckBox* OptionsWidget::AddOptionBool(bool* option,
                                        const std::string& label_text) {
  QCheckBox* checkbox = new QCheckBox(this);
  checkbox->setChecked(*option);

  AddOptionRow(label_text, checkbox, option);

  options_bool_.emplace_back(checkbox, option);

  return checkbox;
}

QLineEdit* OptionsWidget::AddOptionText(std::string* option,
                                        const std::string& label_text) {
  QLineEdit* line_edit = new QLineEdit(this);
  line_edit->setText(QString::fromStdString(*option));

  AddOptionRow(label_text, line_edit, option);

  options_text_.emplace_back(line_edit, option);

  return line_edit;
}

QLineEdit* OptionsWidget::AddOptionPath(std::filesystem::path* option,
                                        const std::string& label_text,
                                        bool directory) {
  QLineEdit* line_edit = new QLineEdit(this);
  line_edit->setText(QString::fromStdString(option->string()));

  AddOptionRow(label_text, line_edit, option);

  auto SelectPathFunc = [this, line_edit, directory]() {
    line_edit->setText(
        directory ? QFileDialog::getExistingDirectory(this, tr("Select folder"))
                  : QFileDialog::getOpenFileName(this, tr("Select file")));
  };

  QPushButton* select_button = new QPushButton(
      directory ? tr("Select folder") : tr("Select file"), this);
  select_button->setFont(font());
  connect(select_button, &QPushButton::released, this, SelectPathFunc);
  grid_layout_->addWidget(select_button, grid_layout_->rowCount(), 1);

  options_path_.emplace_back(line_edit, option);

  return line_edit;
}

QLineEdit* OptionsWidget::AddOptionFilePath(std::filesystem::path* option,
                                            const std::string& label_text) {
  return AddOptionPath(option, label_text, /*directory=*/false);
}

QLineEdit* OptionsWidget::AddOptionDirPath(std::filesystem::path* option,
                                           const std::string& label_text) {
  return AddOptionPath(option, label_text, /*directory=*/true);
}

QComboBox* OptionsWidget::AddOptionBundleAdjustmentBackend(
    BundleAdjustmentBackend* option, const std::string& label_text) {
  QComboBox* combo_box = new QComboBox(this);
  for (const BundleAdjustmentBackend backend : {
           BundleAdjustmentBackend::CERES,
#ifdef CASPAR_ENABLED
           BundleAdjustmentBackend::CASPAR,
#endif
#ifdef ARAEL_ENABLED
           BundleAdjustmentBackend::ARAEL,
#endif
       }) {
    combo_box->addItem(QString::fromStdString(std::string(
                           BundleAdjustmentBackendToString(backend))),
                       static_cast<int>(backend));
  }
  combo_box->setCurrentIndex(combo_box->findData(static_cast<int>(*option)));

  AddOptionRow(label_text, combo_box, option);

  options_ba_backend_.emplace_back(combo_box, option);

  return combo_box;
}

#ifdef ARAEL_ENABLED
QComboBox* OptionsWidget::AddOptionAraelGpu(AraelGpu* gpu,
                                            int* gpu_index,
                                            const std::string& label_text) {
  const std::vector<AraelGpuDevice>& devices = AraelAvailableGpus();
  QComboBox* combo_box = new QComboBox(this);
  combo_box->addItem("NONE (the host)", AraelGpuItem(AraelGpu::NONE, 0));
  // AUTO solves on the first of the machine's GPUs.
  combo_box->addItem(
      QString::fromStdString("AUTO (" +
                             (devices.empty()
                                  ? std::string("no GPU found: the host")
                                  : AraelGpuDeviceText(devices.front())) +
                             ")"),
      AraelGpuItem(AraelGpu::AUTO, 0));
  for (const AraelGpuDevice& device : devices) {
    combo_box->addItem(QString::fromStdString(AraelGpuDeviceText(device)),
                       AraelGpuItem(device.gpu, device.index));
  }
  combo_box->setCurrentIndex(
      combo_box->findData(AraelGpuItem(*gpu, *gpu_index)));

  AddOptionRow(label_text, combo_box, gpu);

  options_arael_gpu_.push_back({combo_box, gpu, gpu_index});

  return combo_box;
}
#endif

void OptionsWidget::AddSpacer() {
  QLabel* label = new QLabel("", this);
  label->setFont(font());
  grid_layout_->addWidget(label, grid_layout_->rowCount(), 0, 2, 1);
}

void OptionsWidget::AddSection(const std::string& title) {
  QLabel* label = new QLabel(tr(title.c_str()), this);
  label->setFont(font());
  label->setContentsMargins(0, 0, 0, 5);
  grid_layout_->addWidget(
      label, grid_layout_->rowCount(), 0, 1, 2, Qt::AlignHCenter);
}

void OptionsWidget::SetOptionToolTip(void* option, const std::string& text) {
  const auto& [label, widget] = option_rows_.at(option);
  label->setToolTip(QString::fromStdString(text));
  widget->setToolTip(QString::fromStdString(text));
}

int OptionsWidget::AddRowGroup(const std::function<void()>& add_rows) {
  const int first_row = grid_layout_->rowCount();
  add_rows();
  row_groups_.emplace_back(first_row, grid_layout_->rowCount());
  return static_cast<int>(row_groups_.size()) - 1;
}

void OptionsWidget::SetRowGroupVisible(const int group, const bool visible) {
  const auto [first_row, end_row] = row_groups_.at(group);
  for (int row = first_row; row < end_row; ++row) {
    for (int column = 0; column < grid_layout_->columnCount(); ++column) {
      // A spanning item (a section, a spacer) is found at each of its cells;
      // setting it again is harmless.
      QLayoutItem* item = grid_layout_->itemAtPosition(row, column);
      if (item == nullptr) {
        continue;
      }
      if (QWidget* widget = item->widget()) {
        widget->setVisible(visible);
      } else if (QLayout* layout = item->layout()) {
        for (int i = 0; i < layout->count(); ++i) {
          if (QWidget* widget = layout->itemAt(i)->widget()) {
            widget->setVisible(visible);
          }
        }
      }
    }
  }
}

void OptionsWidget::ShowRowGroupsOfBackend(
    QComboBox* backend_combo_box,
    std::vector<std::pair<BundleAdjustmentBackend, int>> row_groups) {
  auto show = [this, backend_combo_box, row_groups = std::move(row_groups)]() {
    const auto backend = static_cast<BundleAdjustmentBackend>(
        backend_combo_box->currentData().toInt());
    for (const auto& [group_backend, group] : row_groups) {
      SetRowGroupVisible(group, group_backend == backend);
    }
  };
  show();
  connect(backend_combo_box,
          QOverload<int>::of(&QComboBox::currentIndexChanged),
          this,
          show);
}

void OptionsWidget::ReadOptions() {
  for (auto& option : options_int_) {
    option.first->setValue(*option.second);
  }

  for (auto& option : options_int_unlimited_) {
    option.first->setValue(
        UnlimitedOptionToSpinbox(*option.second, option.first->maximum()));
  }

  for (auto& option : options_double_) {
    option.first->setValue(*option.second);
  }

  for (auto& option : options_double_log_) {
    option.first->setValue(std::log10(*option.second));
  }

  for (auto& option : options_bool_) {
    option.first->setChecked(*option.second);
  }

  for (auto& option : options_text_) {
    option.first->setText(QString::fromStdString(*option.second));
  }

  for (auto& option : options_path_) {
    option.first->setText(QString::fromStdString(option.second->string()));
  }

  for (auto& option : options_ba_backend_) {
    option.first->setCurrentIndex(
        option.first->findData(static_cast<int>(*option.second)));
  }

#ifdef ARAEL_ENABLED
  for (auto& option : options_arael_gpu_) {
    option.combo_box->setCurrentIndex(option.combo_box->findData(
        AraelGpuItem(*option.gpu, *option.gpu_index)));
  }
#endif
}

void OptionsWidget::WriteOptions() {
  for (auto& option : options_int_) {
    *option.second = option.first->value();
  }

  for (auto& option : options_int_unlimited_) {
    *option.second = UnlimitedSpinboxToOption(option.first->value());
  }

  for (auto& option : options_double_) {
    *option.second = option.first->value();
  }

  for (auto& option : options_double_log_) {
    *option.second = std::pow(10, option.first->value());
  }

  for (auto& option : options_bool_) {
    *option.second = option.first->isChecked();
  }

  for (auto& option : options_text_) {
    *option.second = option.first->text().toUtf8().constData();
  }

  for (auto& option : options_path_) {
    *option.second = option.first->text().toUtf8().constData();
  }

  // No selection: the option names a backend this binary does not build,
  // and stays as it is.
  for (auto& option : options_ba_backend_) {
    if (option.first->currentIndex() >= 0) {
      *option.second = static_cast<BundleAdjustmentBackend>(
          option.first->currentData().toInt());
    }
  }

#ifdef ARAEL_ENABLED
  // No selection: the options name a GPU that is not in the list (a GPU the
  // machine lacks, or arael's CPU device), and stay as they are.
  for (auto& option : options_arael_gpu_) {
    if (option.combo_box->currentIndex() >= 0) {
      const QPoint item = option.combo_box->currentData().toPoint();
      *option.gpu = static_cast<AraelGpu>(item.x());
      if (IsAraelGpuByName(*option.gpu)) {
        *option.gpu_index = item.y();
      }
    }
  }
#endif
}

void OptionsWidget::showEvent(QShowEvent* event) { ReadOptions(); }

void OptionsWidget::closeEvent(QCloseEvent* event) { WriteOptions(); }

void OptionsWidget::hideEvent(QHideEvent* event) { WriteOptions(); }

void OptionsWidget::ShowOption(void* option) {
  SetRowVisible(option_rows_, option, /*visible=*/true);
}

void OptionsWidget::HideOption(void* option) {
  SetRowVisible(option_rows_, option, /*visible=*/false);
}

void OptionsWidget::ShowWidget(QWidget* widget) {
  SetRowVisible(widget_rows_, widget, /*visible=*/true);
}

void OptionsWidget::HideWidget(QWidget* widget) {
  SetRowVisible(widget_rows_, widget, /*visible=*/false);
}

void OptionsWidget::ShowLayout(QLayout* layout) {
  SetRowVisible(layout_rows_, layout, /*visible=*/true);
}

void OptionsWidget::HideLayout(QLayout* layout) {
  SetRowVisible(layout_rows_, layout, /*visible=*/false);
}

}  // namespace colmap
