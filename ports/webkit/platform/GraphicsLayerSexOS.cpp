// SPDX-License-Identifier: GPL-3.0-only
// SexOS port of WebKit (ports/webkit). Pages are painted in one pass on the processor
// (accelerated compositing is off), so no layer of this kind is ever drawn from. WebCore
// still makes a few (page overlays): they hold their tree and nothing else.

#include "config.h"
#include "GraphicsLayer.h"

#include "GraphicsLayerFactory.h"

namespace WebCore {

class GraphicsLayerSexOS final : public GraphicsLayer {
public:
    GraphicsLayerSexOS(Type type, GraphicsLayerClient& client)
        : GraphicsLayer(type, client)
    {
    }
    ~GraphicsLayerSexOS() { willBeDestroyed(); }

    void setNeedsDisplay() final { }
    void setNeedsDisplayInRect(const FloatRect&, ShouldClipToLayer) final { }
};

Ref<GraphicsLayer> GraphicsLayer::create(GraphicsLayerFactory* factory, GraphicsLayerClient& client, Type type)
{
    if (factory)
        return factory->createGraphicsLayer(type, client);
    return adoptRef(*new GraphicsLayerSexOS(type, client));
}

}
