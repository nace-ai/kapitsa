# The Nano library is compiled only when a matching checkpoint loads.
file(READ "${SRC_DIR}/common.h" SOURCE)
file(GLOB METALS "${SRC_DIR}/mistral5/*.metal")
list(SORT METALS)
foreach(m IN LISTS METALS)
  file(READ "${m}" BODY)
  string(APPEND SOURCE "\n${BODY}\n")
endforeach()
file(WRITE "${OUT}" "// generated\nnamespace ni { extern const char* const kMistral5KernelSource; const char* const kMistral5KernelSource = R\"NIKERNEL(${SOURCE})NIKERNEL\"; }\n")
