// SPDX-License-Identifier: GPL-3.0-only
// SexOS port of WebKit (ports/webkit): which part of a host name is a registry's and which
// is the site's own. WebCore partitions storage and judges "same site" by this.
//
// The Public Suffix List is the host's (SexOSPlatform.h, `public_suffix`): it needs it for
// cookies anyway. Without a host the rule of thumb below stands in: one label, or two
// when the second-level label is a well-known registry one such as co.uk.

#include "config.h"
#include "PublicSuffixStore.h"

#include "SexOSPlatform.h"
#include <wtf/text/CString.h>
#include <wtf/text/StringView.h>

namespace WebCore {

// The registry's part of `domain` by the host's list, as a count of characters from the
// end; nullopt when there is no host list to ask.
static std::optional<unsigned> listedSuffix(StringView domain)
{
    auto* host = SexOSDesktop::host();
    if (!host || !host->public_suffix)
        return std::nullopt;
    auto name = domain.toString().convertToASCIILowercase().utf8();
    size_t length = host->public_suffix(host->context, name.data());
    return static_cast<unsigned>(std::min<size_t>(length, name.length()));
}

static bool isRegistryLabel(StringView label)
{
    static constexpr ASCIILiteral labels[] = { "co"_s, "com"_s, "org"_s, "net"_s, "gov"_s, "edu"_s, "ac"_s, "or"_s, "ne"_s, "go"_s, "mil"_s, "nom"_s };
    for (auto known : labels) {
        if (equalIgnoringASCIICase(label, known))
            return true;
    }
    return false;
}

// How many trailing labels of `domain` are the registry's: 1, or 2 for names like co.uk.
static unsigned suffixLabels(const Vector<StringView>& labels)
{
    if (labels.size() >= 2 && labels.last().length() == 2 && isRegistryLabel(labels[labels.size() - 2]))
        return 2;
    return 1;
}

static Vector<StringView> labelsOf(StringView domain)
{
    Vector<StringView> labels;
    for (auto label : domain.split('.'))
        labels.append(label);
    return labels;
}

bool PublicSuffixStore::platformIsPublicSuffix(StringView domain) const
{
    if (domain.isEmpty())
        return false;
    if (auto suffix = listedSuffix(domain))
        return *suffix && *suffix == domain.length();
    auto labels = labelsOf(domain);
    return !labels.isEmpty() && labels.size() <= suffixLabels(labels);
}

String PublicSuffixStore::platformTopPrivatelyControlledDomain(StringView domain) const
{
    // The cookie form may start with dots.
    unsigned start = 0;
    while (start < domain.length() && domain[start] == '.')
        ++start;
    domain = domain.substring(start);
    if (auto suffix = listedSuffix(domain); suffix && *suffix && domain.containsOnlyASCII()) {
        if (*suffix >= domain.length())
            return { };
        // The label before the registry's part, and that part.
        unsigned before = domain.length() - *suffix - 1; // the dot
        if (domain[before] != '.')
            return { };
        unsigned from = 0;
        for (unsigned i = before; i > 0; --i) {
            if (domain[i - 1] == '.') {
                from = i;
                break;
            }
        }
        return domain.substring(from).convertToASCIILowercase();
    }
    auto labels = labelsOf(domain);
    unsigned suffix = labels.isEmpty() ? 0 : suffixLabels(labels);
    if (labels.size() <= suffix)
        return { };
    // Addresses in digits are their own site.
    bool digitsOnly = true;
    for (unsigned i = 0; i < domain.length(); ++i)
        digitsOnly = digitsOnly && (isASCIIDigit(domain[i]) || domain[i] == '.');
    if (digitsOnly)
        return domain.toString();
    StringView first = labels[labels.size() - suffix - 1];
    unsigned offset = static_cast<unsigned>(first.span8().data() - domain.span8().data());
    return domain.substring(offset).convertToASCIILowercase();
}

}
