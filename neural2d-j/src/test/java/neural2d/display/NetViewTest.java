package neural2d.display;

import java.io.ByteArrayInputStream;
import java.util.HashSet;
import java.util.Set;
import neural2d.Layer;
import neural2d.LayerType;
import neural2d.Net;
import neural2d.NetElementVisitor;
import neural2d.Neuron;
import neural2d.config.NetConfig;
import org.junit.Test;
import static org.junit.Assert.*;

/**
 * Checks where the model of the net puts the layers. Needs no screen.
 */
public class NetViewTest
{
    private static String layer(String tag, String name, String size, String... from)
    {
        StringBuilder xml = new StringBuilder("<" + tag + "><name>" + name + "</name><size>" + size + "</size>");
        for (String f : from) {
            xml.append("<from>").append(f).append("</from>");
        }
        return xml + "</" + tag + ">";
    }

    // Lay out the net, and check that no two neurons are in the same place.
    private static String planes(String layers, String output) throws Exception
    {
        String xml = "<net><topology>" + layer("input", "in", "4x4") + "<layers>" + layers + "</layers>"
                + output + "</topology></net>";
        Net net = new Net(NetConfig.parseConfig(new ByteArrayInputStream(xml.getBytes("UTF-8"))), 1);
        final NetView view = new NetView(net, null, null, null);
        view.resize(10, 10, 10);
        view.layout();

        final Set<String> positions = new HashSet<>();
        final StringBuilder result = new StringBuilder();
        net.accept(new NetElementVisitor()
        {
            private float x;

            @Override
            public boolean visit(Layer layer)
            {
                if (layer.getLayerType() == LayerType.BIAS) {
                    return false;
                }
                PlaneView plane = view.getPlaneView(view.getLayerView(layer));
                result.append(layer.getName()).append(Math.round(plane.pos[0] / plane.size[0] - 0.5f)).append(" ");
                return true;
            }

            @Override
            public boolean visit(Neuron neuron)
            {
                float[] pos = view.getLayerView(neuron.getLayer()).getNeuronView(neuron).pos;
                assertTrue(positions.add(pos[0] + "," + pos[1] + "," + pos[2]));
                for (float p : pos) {
                    assertTrue(p > 0 && p < 10);
                }
                return false;
            }
        });
        return result.toString().trim();
    }

    @Test
    public void testChain() throws Exception
    {
        assertEquals("in0 a1 out2", planes(layer("layer", "a", "3x3", "in"), layer("output", "out", "1x3", "a")));
    }

    @Test
    public void testSiblingsShareAPlane() throws Exception
    {
        assertEquals("in0 e1 d1 c1 b1 a1 out2", planes(layer("layer", "a", "3x3", "in") + layer("layer", "b", "2x2", "in")
                + layer("layer", "c", "3x3", "in") + layer("layer", "d", "1x5", "in") + layer("layer", "e", "5x1", "in"),
                layer("output", "out", "1x3", "a", "b", "c", "d", "e")));
    }

    @Test
    public void testSkippedLayers() throws Exception
    {
        // The input layer is connected to all of the others
        assertEquals("in0 a1 b2 out3", planes(layer("layer", "a", "3x3", "in") + layer("layer", "b", "3x3", "in", "a"),
                layer("output", "out", "1x3", "in", "b")));
    }

    @Test
    public void testOutputLayerIsAlone() throws Exception
    {
        assertEquals("in0 a1 b2 out3", planes(layer("layer", "a", "3x3", "in") + layer("layer", "b", "3x3", "a"),
                layer("output", "out", "1x3", "a")));
    }
}
