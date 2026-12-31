package neural2d;

import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import neural2d.config.ConfigurationException;
import neural2d.config.NetConfig;
import neural2d.config.SampleConfig;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;
import org.junit.Test;

/**
 * Tests of whole nets. Weights are seeded so that every run is the same.
 */
public class NetTest
{
    private static final String XOR = "<sampleSet><inputSize>1x2</inputSize><targetSize>1x1</targetSize><samples>"
            + "<sample><input>-1 -1</input><target>-1</target></sample>"
            + "<sample><input>-1 1</input><target>1</target></sample>"
            + "<sample><input>1 -1</input><target>1</target></sample>"
            + "<sample><input>1 1</input><target>-1</target></sample>"
            + "</samples></sampleSet>";

    private static String layer(String tag, String name, String size, String from, String extra)
    {
        return "<" + tag + "><name>" + name + "</name><size>" + size + "</size>"
                + (from == null ? "" : "<from>" + from + "</from>") + extra + "</" + tag + ">";
    }

    private static String net(String input, String hidden, String output, String params)
    {
        return "<net><topology>" + input + "<layers>" + hidden + "</layers>" + output
                + "</topology><trainingParams>" + params + "</trainingParams></net>";
    }

    private static NetConfig config(String xml) throws Exception
    {
        File f = File.createTempFile("net", ".xml");
        try {
            try (OutputStream os = new FileOutputStream(f)) {
                os.write(xml.getBytes("UTF-8"));
            }
            return NetConfig.parseConfig(f);
        } finally {
            f.delete();
        }
    }

    private static List<Connection> connections(Net net)
    {
        final List<Connection> result = new ArrayList<>();
        net.accept(new NetElementVisitor()
        {
            @Override
            public boolean visit(Connection c)
            {
                result.add(c);
                return true;
            }
        });
        return result;
    }

    private static Layer layer(Net net, final String name)
    {
        final Layer[] result = new Layer[1];
        net.accept(new NetElementVisitor()
        {
            @Override
            public boolean visit(Layer l)
            {
                if(l.getName().equals(name)){
                    result[0] = l;
                }
                return false;
            }
        });
        return result[0];
    }

    private static Net create(String xml, String samples) throws Exception
    {
        Net net = new Net(config(xml));
        Random random = new Random(1);
        for(Connection c: connections(net)){
            if(!c.getToNeuron().getLayer().isConvolutionLayer()){
                c.setWeight((random.nextDouble() - 0.5)
                        / Math.sqrt(c.getToNeuron().getNumBackConnections()));
            }
        }
        if(samples != null){
            net.sampleSet.loadSamples(SampleConfig.parseConfig(
                    new ByteArrayInputStream(samples.getBytes("UTF-8")), true));
        }
        return net;
    }

    private static Matrix random(int rows, int cols)
    {
        Random random = new Random(2);
        Matrix m = new Matrix(rows, cols);
        for(int r = 0; r < rows; r++){
            for(int c = 0; c < cols; c++){
                m.set(r, c, random.nextDouble() * 2.0 - 1.0);
            }
        }
        return m;
    }

    // Compare the weight changes made by backprop with the measured slope of the error.
    private static void checkGradients(String xml, int inRows, int inCols, int outRows, int outCols)
            throws Exception
    {
        Net net = create(xml, null);
        Sample sample = Sample.createSample(random(inRows, inCols), random(outRows, outCols));
        net.sampleSet.getSamples().add(sample);
        List<Connection> conns = connections(net);
        List<Double> slopes = new ArrayList<>();
        double h = 1e-5;
        for(Connection c: conns){
            double w = c.getWeight();
            c.setWeight(w + h);
            double up = net.averageError();
            c.setWeight(w - h);
            double down = net.averageError();
            c.setWeight(w);
            slopes.add((up - down) / (2 * h) * outRows * outCols);
        }
        net.feedForward(sample);
        net.backProp(sample);
        for(int i = 0; i < conns.size(); i++){
            Connection c = conns.get(i);
            double expected = c.getToNeuron().getLayer().isConvolutionLayer() ? 0.0 : -slopes.get(i);
            assertEquals(c.toString(), expected, c.getDeltaWeight(), 1e-6);
        }
    }

    @Test
    public void testGradients() throws Exception
    {
        for(String tf: new String[]{"tanh", "logistic", "gaussian", "identity", "ramp"}){
            String t = "<tf>" + tf + "</tf>";
            for(String lambda: new String[]{"0", "0.1"}){
                checkGradients(net(layer("input", "i", "2x3", null, ""),
                        layer("layer", "a", "3x2", "i", t) + layer("layer", "b", "1x4", "a", t),
                        layer("output", "o", "1x2", "b", t),
                        "<eta>1</eta><lambda>" + lambda + "</lambda>"), 2, 3, 1, 2);
            }
        }
    }

    @Test
    public void testGradientsOfParallelLayer() throws Exception
    {
        checkGradients(net(layer("input", "i", "1x2", null, ""),
                layer("layer", "a", "3x100", "i", ""),
                layer("output", "o", "1x1", "a", ""), "<eta>1</eta>"), 1, 2, 1, 1);
    }

    @Test
    public void testGradientsThroughConvolution() throws Exception
    {
        checkGradients(net(layer("input", "i", "4x5", null, ""),
                layer("layer", "a", "4x5", "i", "")
                + layer("layer", "c", "4x5", "a", "<convolve rows=\"2\" cols=\"3\">\n 1 2 3\n -1 0 2\n</convolve>"),
                layer("output", "o", "1x2", "c", ""), "<eta>1</eta>"), 4, 5, 1, 2);
    }

    @Test
    public void testParallelCommandVisitsEachNeuronOnce() throws Exception
    {
        Net net = create(net(layer("input", "i", "1x2", null, ""),
                layer("layer", "a", "30x31", "i", ""),
                layer("output", "o", "1x1", "a", ""), ""), null);
        double count = layer(net, "a").executeCommand(new Command<Neuron,Double>()
        {
            @Override
            public JoinableResult<Double> execute(Neuron n)
            {
                return new DoubleResult(1.0);
            }

            @Override
            public boolean canParallelize()
            {
                return true;
            }
        });
        assertEquals(930.0, count, 0.0);
    }

    private static String sources(Net net, String layer, int row, int col)
    {
        StringBuilder buff = new StringBuilder();
        Neuron to = layer(net, layer).getNeuron(row, col);
        for(Connection c: connections(net)){
            Neuron from = c.getFromNeuron();
            if(c.getToNeuron() == to && from.getLayer().getLayerType() != LayerType.BIAS){
                buff.append(from.getRow()).append(',').append(from.getColumn()).append(' ');
            }
        }
        return buff.toString().trim();
    }

    @Test
    public void testRadius() throws Exception
    {
        // The radius is columns x rows
        String input = layer("input", "i", "4x6", null, "");
        String output = layer("output", "o", "1x1", "a", "");
        Net net = create(net(input, layer("layer", "a", "4x6", "i", "<radius>0x0</radius>"), output, ""), null);
        assertEquals("2,5", sources(net, "a", 2, 5));
        net = create(net(input, layer("layer", "a", "4x6", "i", "<radius rectangular=\"true\">2x1</radius>"), output, ""), null);
        assertEquals("0,3 0,4 0,5 1,3 1,4 1,5", sources(net, "a", 0, 5));
        net = create(net(input, layer("layer", "a", "4x6", "i", "<radius>1x1</radius>"), output, ""), null);
        assertEquals("1,2 2,1 2,2 2,3 3,2", sources(net, "a", 2, 2));
        // The ellipse stays centered on the neuron at the edge of the layer
        assertEquals("0,0 0,1 1,0", sources(net, "a", 0, 0));
    }

    @Test
    public void testConvolutionOutput() throws Exception
    {
        Net net = create(net(layer("input", "i", "3x3", null, ""),
                layer("layer", "c", "3x3", "i", "<convolve rows=\"3\" cols=\"3\">1 2 3 4 5 6 7 8 9</convolve>"),
                layer("output", "o", "1x1", "c", ""), ""), null);
        Matrix in = new Matrix(3, 3);
        in.set(0, 1, 1.0);
        net.feedForward(Sample.createSample(in, null));
        Layer c = layer(net, "c");
        assertEquals(6.0, c.getNeuron(0, 0).getOutput(), 0.0);
        assertEquals(5.0, c.getNeuron(0, 1).getOutput(), 0.0);
        assertEquals(4.0, c.getNeuron(0, 2).getOutput(), 0.0);
        assertEquals(2.0, c.getNeuron(1, 1).getOutput(), 0.0);
        assertEquals(0.0, c.getNeuron(2, 1).getOutput(), 0.0);
    }

    @Test(timeout = 20000)
    public void testTrainSaveAndReload() throws Exception
    {
        String xml = net(layer("input", "i", "1x2", null, ""),
                layer("layer", "a", "1x4", "i", ""), layer("output", "o", "1x1", "a", ""),
                "<eta>0.01</eta><alpha>0.5</alpha><errorThreshold>0.001</errorThreshold>"
                + "<shuffleSamples>false</shuffleSamples><reportEveryNth>100000</reportEveryNth>");
        Net net = create(xml, XOR);
        assertTrue(net.train());
        assertTrue(net.validate());

        File f = File.createTempFile("trained", ".xml");
        try {
            config(xml).writeTrainedNOM(net, f);
            Net loaded = new Net(NetConfig.parseConfig(f));
            loaded.sampleSet.getSamples().addAll(net.sampleSet.getSamples());
            assertEquals(net.averageError(), loaded.averageError(), 1e-12);
            assertTrue(loaded.validate());
        } finally {
            f.delete();
        }
    }

    @Test
    public void testSinglePassIsNotReportedAsSolved() throws Exception
    {
        assertFalse(create(net(layer("input", "i", "1x2", null, ""),
                layer("layer", "a", "1x4", "i", ""), layer("output", "o", "1x1", "a", ""),
                "<repeatSamples>false</repeatSamples>"), XOR).train());
    }

    @Test
    public void testLayersMayBeInAnyOrder() throws Exception
    {
        NetConfig config = config("<?xml version=\"1.0\"?>\n" + net(layer("input", "i", "1x2", null, ""),
                layer("layer", "b", "1x3", "a", "") + layer("layer", "a", "1x4", "i", ""),
                layer("output", "o", "1x1", "b", ""), ""));
        assertEquals("a", config.getTopologyConfig().getHiddenLayerConfig().get(0).getLayerName());
        assertEquals("b", config.getTopologyConfig().getHiddenLayerConfig().get(1).getLayerName());
    }

    @Test
    public void testBranchesAreRejected() throws Exception
    {
        try {
            config(net(layer("input", "i", "1x2", null, ""),
                    layer("layer", "a", "1x4", "i", "") + layer("layer", "b", "1x3", "i", ""),
                    layer("output", "o", "1x1", "a", ""), ""));
            fail("Expected a ConfigurationException");
        } catch (ConfigurationException e) {
            assertTrue(e.getMessage(), e.getMessage().contains("single chain"));
        }
    }

    @Test
    public void testSampleSizeMismatch() throws Exception
    {
        Net net = create(net(layer("input", "i", "2x1", null, ""), "",
                layer("output", "o", "1x1", "i", ""), ""), XOR);
        try {
            net.run();
            fail("Expected a SampleException");
        } catch (Net.SampleException e) {
            assertTrue(e.getMessage(), e.getMessage().contains("1x2"));
        }
    }

    @Test
    public void testBmpImage() throws Exception
    {
        // 2 rows x 3 columns; rows are padded to 12 bytes and stored bottom to top
        byte[] bmp = new byte[54 + 24];
        bmp[0] = 'B'; bmp[1] = 'M'; bmp[10] = 54; bmp[14] = 40;
        bmp[18] = 3; bmp[22] = 2; bmp[26] = 1; bmp[28] = 24;
        bmp[54] = (byte)200;             // bottom left: blue
        bmp[54 + 12 + 2] = (byte)255;    // top left: red
        bmp[54 + 12 + 6 + 1] = (byte)128; // top right: green
        File f = File.createTempFile("image", ".bmp");
        try {
            try (OutputStream os = new FileOutputStream(f)) {
                os.write(bmp);
            }
            String xml = "<sampleSet><inputSize>2x3</inputSize><samples><sample><input><img src=\""
                    + f.toURI().toURL() + "\"/></input></sample></samples></sampleSet>";
            double[][] expected = {{255, 0, 0, 0}, {0, 0, 128, 0}, {0, 0, 0, 200},
                {0.3 * 255, 0, 0.6 * 128, 0.1 * 200}};
            for(ColorChannel ch: ColorChannel.values()){
                Net net = create(net(layer("input", "i", "2x3", null, "<channel>" + ch + "</channel>"), "",
                        layer("output", "o", "1x1", "i", ""), ""), null);
                net.sampleSet.loadSamples(SampleConfig.parseConfig(
                        new ByteArrayInputStream(xml.getBytes("UTF-8")), false));
                net.run();
                Layer in = layer(net, "i");
                double[] e = expected[ch.ordinal()];
                assertEquals(e[0] / 256, in.getNeuron(0, 0).getOutput(), 1e-9);
                assertEquals(e[1] / 256, in.getNeuron(0, 1).getOutput(), 1e-9);
                assertEquals(e[2] / 256, in.getNeuron(0, 2).getOutput(), 1e-9);
                assertEquals(e[3] / 256, in.getNeuron(1, 0).getOutput(), 1e-9);
            }
        } finally {
            f.delete();
        }
    }
}
