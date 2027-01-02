# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 KPS Authors
#
# Writes OUT, a source file that says which commit SRC stands at. Run at every build, so a tree that has moved on since it
# was configured never names the commit it was at then. "unknown" where SRC is not itself the top of a git tree: an
# unpacked archive inside somebody else's repository must not take that repository's commit. "-dirty" is added when
# tracked files have been changed. Git is asked without taking its locks, so a build never stands in the way of a commit in
# the same tree. OUT is only touched when the answer changes.
#
#   cmake -DSRC=<dir> -DOUT=<file> -P AnnulCommit.cmake

set(commit "unknown")
find_program(GIT_BIN git)
if(GIT_BIN)
  set(git "${CMAKE_COMMAND}" -E env --unset=GIT_DIR --unset=GIT_WORK_TREE --unset=GIT_INDEX_FILE "${GIT_BIN}" --no-optional-locks -C "${SRC}")
  execute_process(COMMAND ${git} rev-parse --show-toplevel
    OUTPUT_VARIABLE top RESULT_VARIABLE no_top ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
  execute_process(COMMAND ${git} rev-parse --verify HEAD
    OUTPUT_VARIABLE head RESULT_VARIABLE no_head ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
  execute_process(COMMAND ${git} status --porcelain --untracked-files=no
    OUTPUT_VARIABLE changed RESULT_VARIABLE no_status ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT no_top AND NOT no_head AND NOT no_status)
    get_filename_component(top "${top}" REALPATH)
    get_filename_component(here "${SRC}" REALPATH)
    if(top STREQUAL here AND head MATCHES "^[0-9a-f]+$")
      set(commit "${head}")
      if(NOT changed STREQUAL "")
        string(APPEND commit "-dirty")
      endif()
    endif()
  endif()
endif()
if(commit STREQUAL "unknown" AND DEFINED ENV{ANNUL_GIT_COMMIT} AND "$ENV{ANNUL_GIT_COMMIT}" MATCHES "^[0-9a-f]+(-dirty)?$")
  set(commit "$ENV{ANNUL_GIT_COMMIT}")
endif()
if(commit STREQUAL "unknown" AND EXISTS "${SRC}/.annul-commit")
  file(READ "${SRC}/.annul-commit" file_commit)
  string(STRIP "${file_commit}" file_commit)
  if(file_commit MATCHES "^[0-9a-f]+(-dirty)?$")
    set(commit "${file_commit}")
  endif()
endif()

set(text "#include \"kps/keel/annul_commit.hpp\"\n\nstd::string_view kps::keel::annul_commit() noexcept { return \"${commit}\"; }\n")
set(had "")
if(EXISTS "${OUT}")
  file(READ "${OUT}" had)
endif()
if(NOT had STREQUAL text)
  file(WRITE "${OUT}" "${text}")
endif()
