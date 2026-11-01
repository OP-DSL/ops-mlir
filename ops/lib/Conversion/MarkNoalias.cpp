#include "ops-mlir/Conversion/Passes.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

#include "llvm/ADT/DenseMap.h"

#include <string>

namespace ops_mlir::ops {

#define GEN_PASS_DEF_OPSMARKNOALIAS
#include "ops-mlir/Conversion/Passes.h.inc"

namespace {

using namespace mlir;

struct OpsMarkNoaliasPass : public impl::OpsMarkNoaliasBase<OpsMarkNoaliasPass> {
  void runOnOperation() override {
    getOperation().walk([&](LLVM::LLVMFuncOp func) {
      // The C interface wrapper takes pointers to descriptors, which convert-func-to-llvm already marks.
      if (func.getName().starts_with("_mlir_ciface_")) return;
      auto abi = func->getAttrOfType<DictionaryAttr>("ops.abi");
      if (!abi) return;
      auto args = abi.getAs<DenseI64ArrayAttr>("noalias_args");
      if (!args) return;
      MLIRContext *ctx = func.getContext();
      SmallVector<unsigned> pointers;
      for (int64_t index : args.asArrayRef())
        if (index >= 0 && static_cast<unsigned>(index) < func.getNumArguments() && isa<LLVM::LLVMPointerType>(func.getArgument(index).getType())) {
          func.setArgAttr(index, LLVM::LLVMDialect::getNoAliasAttrName(), UnitAttr::get(ctx));
          pointers.push_back(static_cast<unsigned>(index));
        }
      if (pointers.size() < 2) return;

      // `noalias` on the arguments is lost where the loops live once OpenMP outlines the parallel region (the pointers then
      // reach the body through a struct), and LLVM gives up vectorising when a loop touches more arrays than it is willing
      // to check for overlap at run time. Scoped alias metadata on the accesses themselves survives outlining: one scope
      // per dat pointer, each access in its own scope and declared not to alias the others.
      auto domain = LLVM::AliasScopeDomainAttr::get(ctx, StringAttr::get(ctx, func.getName()));
      DenseMap<Value, unsigned> scopeOf;
      SmallVector<Attribute> scopes;
      for (auto [k, index] : llvm::enumerate(pointers)) {
        scopes.push_back(LLVM::AliasScopeAttr::get(domain, StringAttr::get(ctx, "dat" + std::to_string(k))));
        scopeOf[func.getArgument(index)] = static_cast<unsigned>(k);
      }
      auto baseScope = [&](Value address) -> int {
        while (address) {
          if (auto it = scopeOf.find(address); it != scopeOf.end()) return static_cast<int>(it->second);
          auto gep = address.getDefiningOp<LLVM::GEPOp>();
          if (!gep) return -1;
          address = gep.getBase();
        }
        return -1;
      };
      func.walk([&](Operation *op) {
        Value address;
        if (auto load = dyn_cast<LLVM::LoadOp>(op)) address = load.getAddr();
        else if (auto store = dyn_cast<LLVM::StoreOp>(op)) address = store.getAddr();
        else return;
        int k = baseScope(address);
        if (k < 0) return;
        SmallVector<Attribute> others;
        for (auto [j, scope] : llvm::enumerate(scopes))
          if (static_cast<int>(j) != k) others.push_back(scope);
        auto iface = cast<LLVM::AliasAnalysisOpInterface>(op);
        iface.setAliasScopes(ArrayAttr::get(ctx, {scopes[k]}));
        iface.setNoAliasScopes(ArrayAttr::get(ctx, others));
      });
    });
  }
};

} // namespace

} // namespace ops_mlir::ops
