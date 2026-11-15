add_mlir_library(OPSMLIRAnalysis
  Footprint.cpp
  ChainDependence.cpp
  FusionCostModel.cpp
  FusionPlanner.cpp
  KernelMetrics.cpp
  Passes.cpp

  LINK_LIBS PUBLIC
  OPSMLIRDialect
  MLIRIR
  MLIRPass
  MLIRArithDialect
  MLIRMathDialect
  MLIRSCFDialect
)
