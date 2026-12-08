// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/ui/bundle_adjustment_widget.h"

#include "colmap/controllers/bundle_adjustment.h"
#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/estimators/bundle_adjustment_arael.h"
#include "colmap/estimators/bundle_adjustment_caspar.h"
#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/ui/main_window.h"
#include "colmap/util/controller_thread.h"

namespace colmap {

BundleAdjustmentWidget::BundleAdjustmentWidget(MainWindow* main_window,
                                               OptionManager* options)
    : OptionsWidget(main_window),
      main_window_(main_window),
      options_(options),
      reconstruction_(nullptr),
      thread_control_widget_(new ThreadControlWidget(this)) {
  setWindowFlags(Qt::Dialog);
  setWindowModality(Qt::ApplicationModal);
  setWindowTitle("Bundle adjustment");

  BundleAdjustmentOptions& bundle_adjustment = *options->bundle_adjustment;

  AddOptionBool(&bundle_adjustment.refine_focal_length, "refine_focal_length");
  AddOptionBool(&bundle_adjustment.refine_principal_point,
                "refine_principal_point");
  AddOptionBool(&bundle_adjustment.refine_extra_params, "refine_extra_params");
  AddOptionBool(&bundle_adjustment.refine_rig_from_world,
                "refine_rig_from_world");
  AddOptionBool(&bundle_adjustment.refine_sensor_from_rig,
                "refine_sensor_from_rig");
  AddOptionBool(&bundle_adjustment.refine_points3D, "refine_points3D");

  AddSection("Priors");
  AddOptionBool(&options->bundle_adjustment->pose_prior.use_position,
                "use_prior_position");
  AddOptionBool(
      &options->bundle_adjustment->pose_prior.overwrite_position_covariance,
      "overwrite_prior_position_covariance");
  for (int i = 0; i < 3; ++i) {
    AddOptionDouble(&options->bundle_adjustment->pose_prior.position_stddev[i],
                    std::string("prior_position_stddev_") + "xyz"[i] + " [m]",
                    1e-3,
                    1e7,
                    0.01,
                    3);
  }
  prior_position_loss_combo_ = new QComboBox(this);
  for (const std::string_view name : CeresLossFunctionTypeStrings()) {
    prior_position_loss_combo_->addItem(
        QString::fromUtf8(name.data(), name.size()));
  }
  connect(
      prior_position_loss_combo_,
      QOverload<int>::of(&QComboBox::currentIndexChanged),
      [options](int idx) {
        options->bundle_adjustment->ceres->prior_position_loss_function_type =
            static_cast<CeresLossFunctionType>(idx);
      });
  AddWidgetRow("prior_position_loss_function", prior_position_loss_combo_);
  AddOptionDouble(&options->bundle_adjustment->ceres->prior_position_loss_scale,
                  "prior_position_loss_scale",
                  1e-3,
                  1e7,
                  0.01,
                  3);

#if defined(CASPAR_ENABLED) || defined(ARAEL_ENABLED)
  AddSpacer();
  AddSection("Bundle Adjustment Backend");
  QComboBox* backend_combo =
      AddOptionBundleAdjustmentBackend(&bundle_adjustment.backend, "backend");
#endif

  // Each backend's section, shown while it is the backend.
  std::vector<std::pair<BundleAdjustmentBackend, int>> backend_sections;

  auto& ceres = bundle_adjustment.ceres->solver_options;
  backend_sections.emplace_back(
      BundleAdjustmentBackend::CERES, AddRowGroup([&] {
        AddSpacer();
        AddSection("Ceres");
        AddOptionInt(&ceres.max_num_iterations, "max_num_iterations");
        AddOptionInt(&ceres.max_linear_solver_iterations,
                     "max_linear_solver_iterations");
        AddOptionDoubleLog(&ceres.function_tolerance,
                           "function_tolerance [10eX]",
                           -1000,
                           1000);
        AddOptionDoubleLog(&ceres.gradient_tolerance,
                           "gradient_tolerance [10eX]",
                           -1000,
                           1000);
        AddOptionDoubleLog(&ceres.parameter_tolerance,
                           "parameter_tolerance [10eX]",
                           -1000,
                           1000);
        AddOptionDoubleLog(&ceres.max_trust_region_radius,
                           "max_trust_region_radius [10eX]",
                           -1000,
                           1000);
        AddOptionInt(&ceres.num_threads, "num_threads", -1);
      }));

#ifdef CASPAR_ENABLED
  backend_sections.emplace_back(
      BundleAdjustmentBackend::CASPAR, AddRowGroup([&] {
        AddSpacer();
        AddSection("Caspar");
        AddOptionText(&bundle_adjustment.caspar->gpu_index,
                      "gpu_index (-1 = auto)");
      }));
#endif

#ifdef ARAEL_ENABLED
  AraelBundleAdjustmentOptions& arael = *bundle_adjustment.arael;
  backend_sections.emplace_back(
      BundleAdjustmentBackend::ARAEL, AddRowGroup([&] {
        AddSpacer();
        AddSection("arael");
        AddOptionAraelGpu(&arael.gpu, &arael.gpu_index, "gpu");
        AddOptionInt(&arael.max_num_iterations, "max_num_iterations");
        AddOptionInt(&arael.num_threads, "num_threads", -1);
      }));
#endif

#if defined(CASPAR_ENABLED) || defined(ARAEL_ENABLED)
  ShowRowGroupsOfBackend(backend_combo, std::move(backend_sections));
#endif

  QPushButton* run_button = new QPushButton(tr("Run"), this);
  grid_layout_->addWidget(run_button, grid_layout_->rowCount(), 1);
  connect(
      run_button, &QPushButton::released, this, &BundleAdjustmentWidget::Run);

  render_action_ = new QAction(this);
  connect(render_action_,
          &QAction::triggered,
          this,
          &BundleAdjustmentWidget::Render,
          Qt::QueuedConnection);
}

void BundleAdjustmentWidget::Show(
    std::shared_ptr<Reconstruction> reconstruction) {
  reconstruction_ = std::move(reconstruction);
  prior_position_loss_combo_->setCurrentIndex(static_cast<int>(
      options_->bundle_adjustment->ceres->prior_position_loss_function_type));
  show();
  raise();
}

void BundleAdjustmentWidget::Run() {
  THROW_CHECK_NOTNULL(reconstruction_);

  WriteOptions();

  auto thread = std::make_unique<ControllerThread<BundleAdjustmentController>>(
      std::make_shared<BundleAdjustmentController>(*options_, reconstruction_));
  thread->AddCallback(Thread::FINISHED_CALLBACK,
                      [this]() { render_action_->trigger(); });

  if (!options_->bundle_adjustment->pose_prior.use_position &&
      !reconstruction_->HasMetricScale()) {
    // Normalize scene for numerical stability and
    // to avoid large scale changes in viewer.
    reconstruction_->Normalize();
  }

  thread_control_widget_->StartThread(
      "Bundle adjusting...", true, std::move(thread));
}

void BundleAdjustmentWidget::Render() { main_window_->RenderNow(); }

}  // namespace colmap
