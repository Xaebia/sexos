// SPDX-License-Identifier: GPL-2.0-or-later OR MIT
#include <string>
#include <vector>

extern "C" int smoke_cxx(void) {
  std::vector<std::string> parts{"c", "++"};
  return static_cast<int>((parts[0] + parts[1]).size());
}
