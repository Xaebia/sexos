// SPDX-License-Identifier: GPL-3.0-only
// SexOS port of WebKit (ports/webkit). WebCore keeps its accessibility tree; nothing on
// SexOS reads it yet, so the notifications that would leave the engine end here.

#include "config.h"
#include "AXObjectCache.h"

#include "AXObjectCacheInlines.h"
#include "AccessibilityObject.h"

namespace WebCore {

void AXObjectCache::attachWrapper(AccessibilityObject& object)
{
    object.setWrapper(adoptRef(*new AccessibilityObjectWrapper()).ptr());
}

void AXObjectCache::postPlatformNotification(AccessibilityObject&, AXNotification) { }
void AXObjectCache::nodeTextChangePlatformNotification(AccessibilityObject*, AXTextChange, unsigned, const String&) { }
void AXObjectCache::frameLoadingEventPlatformNotification(RenderView*, AXLoadingEvent) { }
void AXObjectCache::platformHandleFocusedUIElementChanged(AccessibilityObject*, AccessibilityObject*) { }
void AXObjectCache::handleScrolledToAnchor(const Node&) { }
void AXObjectCache::platformPerformDeferredCacheUpdate() { }

void AccessibilityObject::detachPlatformWrapper(AccessibilityDetachmentType) { }
bool AccessibilityObject::accessibilityIgnoreAttachment() const { return false; }
AccessibilityObjectInclusion AccessibilityObject::accessibilityPlatformIncludesObject() const { return AccessibilityObjectInclusion::DefaultBehavior; }

}
