package neural2d.display;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.logging.Level;
import jgl.GL;
import jgl.GLAUX;
import jgl.GLUT;
import neural2d.Connection;
import neural2d.Layer;
import neural2d.LayerType;
import neural2d.Net;
import neural2d.NetElementVisitor;
import neural2d.Neural2D;

/**
 * <p>
 * @author Michael C. Whidden
 */
class NetView extends View
{

    private final Map<LayerView, PlaneView> planesMap = new HashMap<>();
    private final Map<Layer, LayerView> layersMap = new HashMap<>();
    private final List<PlaneView> planes = new ArrayList<>();
    private final List<LayerView> layers = new ArrayList<>();

    public NetView(Net net, GL myGL, GLAUX myAUX, GLUT myUT)
    {
        super(null, myGL, myAUX, myUT);
        net.accept(new NetViewBuilder());
    }

    public PlaneView getPlaneView(LayerView l)
    {
        return planesMap.get(l);
    }

    public LayerView getLayerView(Layer l)
    {
        return layersMap.get(l);
    }

    public void addLayer(Layer l)
    {
        LayerView view = new LayerView(this, l, myGL, myAUX, myUT);
        layersMap.put(l, view);
        layers.add(view); // for ordering
    }

    @Override
    void layout()
    {
        // Assign each layer to a plane, so that they remain in order
        // of forward propagation, but so that we can arrange them
        // off axis so they don't overlap if multiple layers feed
        // together into a forward layer.
        //
        // The plane number of a layer is the length of the longest path to it
        // from the input layer. The layers are in order of forward propagation,
        // so the plane of a layer is known before we look at its connections.
        planes.clear();
        planesMap.clear();
        final Map<LayerView, Integer> planeNumbers = new HashMap<>();
        for (LayerView layerView : layers) {
            planeNumbers.put(layerView, 0);
        }
        for (LayerView layerView : layers) {
            final int next = planeNumbers.get(layerView) + 1;
            layerView.layer.accept(new NetElementVisitor()
            {
                @Override
                public boolean visit(Connection conn)
                {
                    LayerView to = getLayerView(conn.getToNeuron().getLayer());
                    planeNumbers.put(to, Math.max(next, planeNumbers.get(to)));
                    return false;
                }
            });
        }
        // The output layer always gets the last plane to itself. Other layers may
        // be as far from the input layer if they aren't connected to the output.
        LayerView output = layers.get(layers.size() - 1);
        int last = planeNumbers.get(output);
        for (LayerView layerView : layers) {
            if (layerView != output) {
                last = Math.max(last, planeNumbers.get(layerView) + 1);
            }
        }
        planeNumbers.put(output, last);

        for (int i = 0; i <= last; i++) {
            planes.add(new PlaneView(this, myGL, myAUX, myUT));
        }
        for (LayerView layerView : layers) {
            PlaneView plane = planes.get(planeNumbers.get(layerView));
            plane.addLayer(layerView);
            planesMap.put(layerView, plane);
        }
        if (Neural2D.LOG.isLoggable(Level.FINE)) {
            for (int i = 0; i <= last; i++) {
                StringBuilder names = new StringBuilder();
                for (LayerView layerView : planes.get(i).layers) {
                    names.append(" ").append(layerView.layer.getName());
                }
                Neural2D.LOG.fine("plane " + i + " has layers:" + names);
            }
        }
        int numPlanes = planes.size();
        float planeThickness = size[0] / (numPlanes + 1);
        float nx = pos[0] + planeThickness / 2.0f;
        for (PlaneView plane : planes) {
            plane.reposition(nx,
                    pos[1],
                    pos[2]);
            nx += planeThickness;
            plane.resize(planeThickness, size[1], size[2]);
            plane.layout();
        }
    }

    @Override
    public void reposition(float nx, float ny, float nz)
    {
        super.reposition(nx, ny, nz);
    }

    @Override
    public void render()
    {
        for (LayerView view : layers) {
            view.render();
        }
    }

    class NetViewBuilder extends NetElementVisitor
    {

        @Override
        public boolean visit(Layer layer)
        {
            if (layer.getLayerType() != LayerType.BIAS) {
                addLayer(layer);
            }
            return false;
        }

    }

}
