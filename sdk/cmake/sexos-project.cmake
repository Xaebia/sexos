# SPDX-License-Identifier: GPL-2.0-or-later OR MIT
# Run after every project() under the SexOS toolchain (CMAKE_PROJECT_INCLUDE): the C
# library is POSIX-shaped, so projects take their UNIX paths (library names, headers).
set(UNIX TRUE)
