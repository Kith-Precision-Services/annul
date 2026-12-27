# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KPS Authors
#
# AnnulCommit.cmake on small trees of its own: cmake -DDIR=<empty scratch dir> -P AnnulCommitTest.cmake

find_program(GIT_BIN git)
if(NOT GIT_BIN)
  message(STATUS "[SKIP] no git here")
  return()
endif()
file(REMOVE_RECURSE "${DIR}")
file(MAKE_DIRECTORY "${DIR}/tree/unpacked" "${DIR}/bare")

function(git)
  execute_process(COMMAND "${GIT_BIN}" -C "${DIR}/tree" -c user.name=t -c user.email=t@t -c commit.gpgsign=false ${ARGN}
    OUTPUT_VARIABLE out RESULT_VARIABLE bad ERROR_VARIABLE why OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(bad)
    message(FATAL_ERROR "git ${ARGN}: ${why}")
  endif()
  set(out "${out}" PARENT_SCOPE)
endfunction()
function(expect src want)
  execute_process(COMMAND "${CMAKE_COMMAND}" -DSRC=${src} -DOUT=${DIR}/out.cpp -P "${CMAKE_CURRENT_LIST_DIR}/AnnulCommit.cmake"
    RESULT_VARIABLE bad)
  file(READ "${DIR}/out.cpp" said)
  string(FIND "${said}" "return \"${want}\";" at)
  if(bad OR at EQUAL -1)
    message(FATAL_ERROR "wanted ${want}, got: ${said}")
  endif()
endfunction()

expect("${DIR}/bare" "unknown")  # in no tree, or in one that is not its own
git(init -q)
file(WRITE "${DIR}/tree/a" "1")
git(add a)
git(commit -q -m one)
git(rev-parse HEAD)
expect("${DIR}/tree" "${out}")
file(WRITE "${DIR}/tree/new" "not tracked")
expect("${DIR}/tree" "${out}")
expect("${DIR}/tree/unpacked" "unknown")  # inside a tree that is not its own
file(WRITE "${DIR}/tree/a" "2")
expect("${DIR}/tree" "${out}-dirty")
set(first "${out}")
git(commit -q -a -m two)
git(rev-parse HEAD)
if(out STREQUAL first)
  message(FATAL_ERROR "the second commit is the first")
endif()
expect("${DIR}/tree" "${out}")  # the tree has moved on since the last build
message(STATUS "[PASS] annul_commit")
