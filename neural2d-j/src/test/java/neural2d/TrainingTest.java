package neural2d;

import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.logging.Level;
import neural2d.config.ConfigurationException;
import neural2d.config.NetConfig;
import neural2d.config.SampleConfig;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.assertNull;
import static org.junit.Assert.assertTrue;
import static org.junit.Assert.fail;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

/**
 * Tests of whole nets. Weights are seeded so that every run is the same.
 */
public class TrainingTest
{
    // The samples that go with each net
    private static final Map<Net,SampleSet> SAMPLES = new HashMap<>();

    private static SampleSet samples(Net net)
    {
        if(!SAMPLES.containsKey(net)){
            SAMPLES.put(net, new SampleSet());
        }
        return SAMPLES.get(net);
    }

    @Before
    public void setUp()
    {
        Neural2D.LOG.setLevel(Level.WARNING);
    }

    @After
    public void tearDown()
    {
        Neural2D.LOG.setLevel(null);
        SAMPLES.clear();
    }

    private static final String XOR = "# XOR\n-1 -1 | -1\n-1 1 | 1\n1 -1 | 1\n1 1 | -1\n";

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
            samples(net).loadSamples(SampleConfig.parseConfig(
                    new ByteArrayInputStream(samples.getBytes("UTF-8")), net, true));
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

    private static double averageError(Net net) throws Exception
    {
        return net.getTrainer().averageError(net, samples(net).getSamples());
    }

    // Compare the weight changes made by backprop with the measured slope of the error.
    private static void checkGradients(String xml, int inRows, int inCols, int outRows, int outCols)
            throws Exception
    {
        Net net = create(xml, null);
        Sample sample = Sample.createSample(random(inRows, inCols), random(outRows, outCols));
        samples(net).getSamples().add(sample);
        List<Connection> conns = connections(net);
        List<Double> slopes = new ArrayList<>();
        double h = 1e-5;
        for(Connection c: conns){
            double w = c.getWeight();
            c.setWeight(w + h);
            double up = averageError(net);
            c.setWeight(w - h);
            double down = averageError(net);
            c.setWeight(w);
            slopes.add((up - down) / (2 * h) * outRows * outCols);
        }
        net.compute(sample);
        net.getTrainer().backProp(net, sample);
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
        // The radius is rows x columns, like sizes
        String input = layer("input", "i", "4x6", null, "");
        String output = layer("output", "o", "1x1", "a", "");
        Net net = create(net(input, layer("layer", "a", "4x6", "i", "<radius>0x0</radius>"), output, ""), null);
        assertEquals("2,5", sources(net, "a", 2, 5));
        net = create(net(input, layer("layer", "a", "4x6", "i", "<radius rectangular=\"true\">1x2</radius>"), output, ""), null);
        assertEquals("0,3 0,4 0,5 1,3 1,4 1,5", sources(net, "a", 0, 5));
        // An ellipse that is 2 rows high and 1 column wide in each direction
        net = create(net(input, layer("layer", "a", "4x6", "i", "<radius>2x1</radius>"), output, ""), null);
        assertEquals("0,3 1,3 2,2 2,3 2,4 3,3", sources(net, "a", 2, 3));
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
        net.compute(Sample.createSample(in, null));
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
                + "<dynamicEta>true</dynamicEta><shuffleSamples>false</shuffleSamples><reportEveryNth>100000</reportEveryNth>");
        Net net = create(xml, XOR);
        assertEquals(TrainingResult.SOLVED, net.train(samples(net), null));
        assertTrue(net.validate(samples(net)));

        File f = File.createTempFile("trained", ".xml");
        try {
            config(xml).writeTrainedNOM(net, f);
            Net loaded = new Net(NetConfig.parseConfig(f));
            samples(loaded).getSamples().addAll(samples(net).getSamples());
            assertEquals(averageError(net), averageError(loaded), 1e-12);
            assertTrue(loaded.validate(samples(loaded)));
        } finally {
            f.delete();
        }
    }

    @Test
    public void testSinglePassIsNotReportedAsSolved() throws Exception
    {
        Net net = create(net(layer("input", "i", "1x2", null, ""),
                layer("layer", "a", "1x4", "i", ""), layer("output", "o", "1x1", "a", ""),
                "<repeatSamples>false</repeatSamples>"), XOR);
        assertEquals(TrainingResult.PASS_LIMIT, net.train(samples(net), null));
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

    private static final String IN = layer("input", "i", "1x2", null, "");

    private static void assertRejected(String xml, String message) throws Exception
    {
        try {
            config(xml);
            fail("Expected a ConfigurationException");
        } catch (ConfigurationException e) {
            assertTrue(e.getCause().getMessage(), e.getCause().getMessage().contains(message));
        }
    }

    @Test
    public void testGradientsWithBranches() throws Exception
    {
        // b and c both follow a, and the output layer also sees a directly
        checkGradients(net(IN, layer("layer", "a", "1x3", "i", "")
                + layer("layer", "b", "2x2", "a", "") + layer("layer", "c", "1x2", "a", "<tf>logistic</tf>"),
                layer("output", "o", "1x3", "b", "<from>c</from><from>a</from>"),
                "<eta>1</eta><lambda>0.1</lambda>"), 1, 2, 1, 3);
    }

    @Test
    public void testOutputLayerIsLast() throws Exception
    {
        // b and c lead nowhere
        NetConfig config = config(net(IN, layer("layer", "a", "1x3", "i", "")
                + layer("layer", "b", "1x3", "i", "") + layer("layer", "c", "1x3", "b", ""),
                layer("output", "o", "1x1", "a", ""), ""));
        assertEquals("o", config.getTopologyConfig().getOutputLayerConfig().getLayerName());
        assertEquals("i", config.getTopologyConfig().getInputLayerConfig().getLayerName());
    }

    @Test
    public void testBadTopologiesAreRejected() throws Exception
    {
        assertRejected(net(IN, layer("layer", "a", "1x3", "i", "<from>o</from>"),
                layer("output", "o", "1x1", "a", ""), ""), "output layer");
        assertRejected(net(IN, layer("layer", "a", "1x3", "i", "<from>b</from>") + layer("layer", "b", "1x3", "a", ""),
                layer("output", "o", "1x1", "b", ""), ""), "cycle");
        assertRejected(net(IN, "<layer><name>a</name><from>i</from></layer>",
                layer("output", "o", "1x1", "a", ""), ""), "size");
        assertRejected(net(IN, "<layer><size>1x1</size><from>i</from></layer>",
                layer("output", "o", "1x1", "i", ""), ""), "name");
    }

    @Test
    public void testSameFromLayerTwice() throws Exception
    {
        Net net = create(net(IN, layer("layer", "a", "1x3", "i", "<from>i</from>"),
                layer("output", "o", "1x1", "a", ""), ""), null);
        assertEquals("0,0 0,1", sources(net, "a", 0, 0));
    }

    @Test
    public void testEveryOutputCountsForTheError() throws Exception
    {
        Net net = create(net(IN, "", layer("output", "o", "1x3", "i", ""), ""), null);
        for(Connection c: connections(net)){
            c.setWeight(0.0);
        }
        Matrix target = new Matrix(1, 3);
        target.set(0, 2, 1.0);
        samples(net).getSamples().add(Sample.createSample(new Matrix(1, 2), target));
        assertEquals(1.0 / 6.0, averageError(net), 1e-12);
    }

    @Test
    public void testValidateLooksAtAllSamples() throws Exception
    {
        Net net = create(net(IN, "", layer("output", "o", "1x1", "i", ""), ""), null);
        for(Connection c: connections(net)){
            c.setWeight(0.0);
        }
        // The net answers 0, so only the first sample is right
        for(int i = 0; i < 2; i++){
            Matrix target = new Matrix(1, 1);
            target.set(0, 0, i);
            samples(net).getSamples().add(Sample.createSample(new Matrix(1, 2), target));
        }
        assertFalse(net.validate(samples(net)));
    }

    @Test
    public void testUnknownTrainingParameterIsRejected() throws Exception
    {
        try {
            config(controlled("<lamba>1</lamba>"));
            fail("Expected a ConfigurationException");
        } catch (ConfigurationException e) {
            // The parser lists the parameters that are allowed
            String message = e.getCause().getCause().getMessage();
            assertTrue(message, message.contains("trainingParams"));
        }
    }

    @Test
    public void testSampleSizeMismatch() throws Exception
    {
        Net net = create(net(layer("input", "i", "2x1", null, ""), "",
                layer("output", "o", "1x1", "i", ""), ""), null);
        samples(net).getSamples().add(Sample.createSample(new Matrix(1, 2), null));
        try {
            net.run(samples(net));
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
            String text = "image: " + f.getPath();
            double[][] expected = {{255, 0, 0, 0}, {0, 0, 128, 0}, {0, 0, 0, 200},
                {0.3 * 255, 0, 0.6 * 128, 0.1 * 200}};
            for(ColorChannel ch: ColorChannel.values()){
                Net net = create(net(layer("input", "i", "2x3", null, "<channel>" + ch + "</channel>"), "",
                        layer("output", "o", "1x1", "i", ""), ""), null);
                samples(net).loadSamples(SampleConfig.parseConfig(
                        new ByteArrayInputStream(text.getBytes("UTF-8")), net, false));
                net.run(samples(net));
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

    private static String controlled(String params)
    {
        return net(layer("input", "i", "1x2", null, ""),
                layer("layer", "a", "1x4", "i", ""), layer("output", "o", "1x1", "a", ""),
                "<reportEveryNth>100000</reportEveryNth>" + params);
    }

    // Trains, and returns the log. Uses the net's own random weights.
    private static List<PassResult> train(Net net, TrainingResult expected) throws Exception
    {
        samples(net).loadSamples(SampleConfig.parseConfig(
                new ByteArrayInputStream(XOR.getBytes("UTF-8")), net, true));
        final List<PassResult> log = new ArrayList<>();
        assertEquals(expected, net.train(samples(net), null, new PassResult.Listener()
        {
            @Override
            public void passFinished(PassResult result)
            {
                log.add(result);
            }
        }));
        return log;
    }

    private static String csv(List<PassResult> log)
    {
        StringBuilder buff = new StringBuilder();
        for(PassResult r: log){
            buff.append(r.toCsv()).append('\n');
        }
        return buff.toString();
    }

    @Test
    public void testPassLimitKeepsBestWeights() throws Exception
    {
        // This eta is far too high, so the error goes up and down
        Net net = new Net(config(controlled("<seed>1</seed><eta>0.9</eta><alpha>0.5</alpha><dynamicEta>false</dynamicEta>"
                + "<errorThreshold>0</errorThreshold><maxPasses>40</maxPasses>")));
        List<PassResult> log = train(net, TrainingResult.PASS_LIMIT);
        assertEquals(40, log.size());
        double lowest = Double.POSITIVE_INFINITY;
        for(PassResult r: log){
            assertEquals(r.trainError < lowest, r.best);
            lowest = Math.min(lowest, r.trainError);
        }
        assertTrue(log.get(39).trainError > lowest);
        assertEquals(lowest, net.getBestPass().trainError, 0.0);
        assertEquals(lowest, averageError(net), 1e-12);
    }

    @Test
    public void testDynamicEtaIsTheDefault() throws Exception
    {
        assertTrue(config(controlled("")).getTrainingConfig().isDynamicEta());
        assertFalse(config(controlled("<dynamicEta>false</dynamicEta>")).getTrainingConfig().isDynamicEta());
    }

    @Test
    public void testSeedRepeatsRun() throws Exception
    {
        String params = "<maxPasses>20</maxPasses><testFraction>0.25</testFraction>";
        String seeded = csv(train(new Net(config(controlled(params + "<seed>5</seed>"))), TrainingResult.PASS_LIMIT));
        assertEquals(seeded, csv(train(new Net(config(controlled(params + "<seed>5</seed>"))), TrainingResult.PASS_LIMIT)));
        assertFalse(seeded.equals(csv(train(new Net(config(controlled(params + "<seed>6</seed>"))), TrainingResult.PASS_LIMIT))));

        // A seed that was chosen for us works too
        Net net = new Net(config(controlled(params)));
        String unseeded = csv(train(net, TrainingResult.PASS_LIMIT));
        assertEquals(unseeded, csv(train(new Net(config(controlled(params + "<seed>" + net.getSeed() + "</seed>"))),
                TrainingResult.PASS_LIMIT)));
    }

    @Test
    public void testHeldBackSamples() throws Exception
    {
        Net net = new Net(config(controlled("<seed>1</seed><maxPasses>200</maxPasses><dynamicEta>true</dynamicEta><testFraction>0.25</testFraction>"
                + "<errorThreshold>0</errorThreshold>")));
        List<PassResult> log = train(net, TrainingResult.PASS_LIMIT);
        assertEquals(3, samples(net).getSamples().size());
        assertEquals(1, samples(net).getTestSamples().size());
        assertFalse(samples(net).getSamples().contains(samples(net).getTestSamples().get(0)));
        double lowest = Double.POSITIVE_INFINITY;
        for(PassResult r: log){
            lowest = Math.min(lowest, r.testError);
        }
        assertEquals(lowest, net.getBestPass().testError, 0.0);
        // Nobody can guess the fourth XOR sample from the other three
        PassResult last = log.get(199);
        assertTrue(last.trainError < 0.01);
        assertTrue(last.testError > 0.5);
    }

    @Test
    public void testHoldingBackEverythingIsRejected() throws Exception
    {
        try {
            train(new Net(config(controlled("<testFraction>0.9</testFraction>"))), null);
            fail("Expected an IllegalArgumentException");
        } catch (IllegalArgumentException e) {
            assertTrue(e.getMessage(), e.getMessage().contains("too few samples"));
        }
    }

    @Test(timeout = 20000)
    public void testStopTraining() throws Exception
    {
        final Net net = new Net(config(controlled("<seed>1</seed><errorThreshold>0</errorThreshold>")));
        samples(net).loadSamples(SampleConfig.parseConfig(
                new ByteArrayInputStream(XOR.getBytes("UTF-8")), net, true));
        assertEquals(TrainingResult.STOPPED, net.train(samples(net), null, new PassResult.Listener()
        {
            @Override
            public void passFinished(PassResult result)
            {
                if(result.pass == 10){
                    net.stopTraining();
                }
            }
        }));
        assertNotNull(net.getBestPass());
        assertEquals(net.getBestPass().trainError, averageError(net), 1e-12);
    }

    // Loads samples for a net with 2x3 inputs and 1x2 outputs
    private static List<Sample> parse(String text, boolean needsTargets) throws Exception
    {
        Net net = create(net(layer("input", "i", "2x3", null, ""), "",
                layer("output", "o", "1x2", "i", ""), ""), null);
        return SampleConfig.parseConfig(new ByteArrayInputStream(text.getBytes("UTF-8")), net, needsTargets).getSamples();
    }

    private static void assertBadSamples(String text, String message) throws Exception
    {
        try {
            parse(text, true);
            fail("Expected a ConfigurationException: " + message);
        } catch (ConfigurationException e) {
            assertTrue(e.getMessage(), e.getMessage().contains(message));
        }
    }

    private static String toString(Matrix m)
    {
        StringBuilder buff = new StringBuilder();
        for(int r = 0; m != null && r < m.getNumRows(); r++){
            for(int c = 0; c < m.getNumColumns(); c++){
                buff.append((int)m.get(r, c));
            }
            buff.append('/');
        }
        return buff.toString();
    }

    @Test
    public void testSampleLayouts() throws Exception
    {
        String[] layouts = {
            "1 2 3 4 5 6 | 7 8\n6 5 4 3 2 1 | 0 9",
            "\uFEFF# x\r\n\r\n1 2 3\r\n4 5 6 | 7 8\r\n6 5 4\r\n3 2 1 | 0 9\r\n\r\n",
            "1,2,3,4,5,6,|,7,8\n6,5,4,3,2,1,|,0,9\n",
            "1 2 3 # row\n# between\n4 5 6\n| 7 8\n\n\n  6\t5 4\n3 2 1\n|\n0\n9\n",
            "1 2 3 4 5 6|7 8\n6 5 4 3 2 1|0 9"};
        for(String layout: layouts){
            List<Sample> samples = parse(layout, true);
            assertEquals(layout, 2, samples.size());
            assertEquals("123/456/", toString(samples.get(0).getData()));
            assertEquals("78/", toString(samples.get(0).getTargetVals()));
            assertEquals("654/321/", toString(samples.get(1).getData()));
            assertEquals("09/", toString(samples.get(1).getTargetVals()));
        }
        // Without targets
        List<Sample> samples = parse("1 2 3\n4 5 6\n6 5 4\n3 2 1\n1 2 3 4 5 6 | 7 8\n", false);
        assertEquals(3, samples.size());
        assertEquals("654/321/", toString(samples.get(1).getData()));
        assertNull(samples.get(1).getTargetVals());
        assertEquals("78/", toString(samples.get(2).getTargetVals()));
    }

    @Test
    public void testBadSamplesAreRejected() throws Exception
    {
        String good = "1 2 3 4 5 6 | 7 8\n";
        assertBadSamples("# nothing\n", "no samples");
        assertBadSamples(good + "1 2 3 4 5 | 7 8\n" + good, "line 2 has 5 input values, but the net needs 6 (2x3)");
        assertBadSamples(good + "1 2 3 4 5 6 7 | 7 8\n", "line 2 has 7 input values");
        assertBadSamples(good + "1 2 3 4 5 6 | 7\n" + good, "line 2 has 1 target values");
        assertBadSamples(good + "1 2 3 4 5 6 | 7 8 9\n" + good, "line 2 has 3 target values");
        assertBadSamples(good + "1 2 3 4 5 6 |\n" + good, "line 2 has 0 target values");
        assertBadSamples(good + "1 2 3 4 5 6\n" + good, "line 2 has no target values");
        assertBadSamples(good + "| 7 8\n", "line 2 has 0 input values");
        assertBadSamples("1 2 3\n4 5\n| 7 8\n", "Line 2 has 2 input values, but a row of the 2x3 layer has 3");
        assertBadSamples("1 2\n3 4\n5 6\n| 7 8\n", "Line 1 has 2 input values");
        assertBadSamples("1 2 3\n\n4 5 6 | 7 8\n", "line 1 has 3 input values");
        assertBadSamples("1 2 3 4 5 six | 7 8\n", "Line 1: 'six' is not a number");
        assertBadSamples("1 2 3 4 5 NaN | 7 8\n", "Line 1: 'NaN' is not a number");
        assertBadSamples("1 2 3 4 5 6 | 7 | 8\n", "'|' is not a number");
        assertBadSamples("<sampleSet>\n", "not XML");
        assertBadSamples("image: nowhere.bmp | 7 8\n", "Line 1: image 'nowhere.bmp' could not be loaded");
    }

    // Layers with a radius, two sources and a convolution. The output layer sees all of c, and i.
    private static String weightsNet(String weights)
    {
        return net(layer("input", "i", "3x4", null, ""),
                layer("layer", "a", "3x4", "i", "<radius>1x1</radius>")
                + layer("layer", "c", "3x4", "a", "<convolve rows=\"1\" cols=\"2\">1 2</convolve>"),
                layer("output", "o", "2x1", "c", "<from>i</from>"), "").replace("</net>", weights + "</net>");
    }

    @Test
    public void testSaveAndLoadWeights() throws Exception
    {
        Net net = create(weightsNet(""), null);
        File f = File.createTempFile("trained", ".xml");
        try {
            config(weightsNet("")).writeTrainedNOM(net, f);
            Net loaded = new Net(NetConfig.parseConfig(f));
            List<Connection> expected = connections(net), actual = connections(loaded);
            assertEquals(expected.size(), actual.size());
            for(int i = 0; i < expected.size(); i++){
                assertEquals(expected.get(i).getWeight(), actual.get(i).getWeight(), 0.0);
            }
            String text = new String(java.nio.file.Files.readAllBytes(f.toPath()), "UTF-8");
            assertTrue(text, text.contains("(2,3):"));
            assertTrue(text, text.contains("c(2,3)"));
            assertFalse(text, text.contains("name=\"c\""));
        } finally {
            f.delete();
        }
    }

    @Test
    public void testOrderOfWeights() throws Exception
    {
        Net net = new Net(config(net(IN, layer("layer", "a", "1x2", "i", ""), layer("output", "o", "1x1", "a", "<from>i</from>"), "")
                .replace("</net>", "<weights><layerWeights name=\"a\"># bias\n 1 2 3\n\n(0,1): 4 5 6 # last</layerWeights>"
                + "<layerWeights name=\"o\">10 20 30 40 50</layerWeights></weights></net>")));
        StringBuilder found = new StringBuilder();
        for(Connection c: connections(net)){
            Neuron from = c.getFromNeuron(), to = c.getToNeuron();
            boolean bias = from.getLayer().getLayerType() == LayerType.BIAS;
            found.append(bias ? "b" : from.getLayer().getName() + from.getColumn())
                    .append(to.getLayer().getName()).append(to.getColumn())
                    .append('=').append((int)c.getWeight()).append(' ');
        }
        assertEquals("ba0=1 ba1=4 bo0=10 i0a0=2 i0a1=5 i0o0=40 i1a0=3 i1a1=6 i1o0=50 a0o0=20 a1o0=30",
                found.toString().trim());
    }

    @Test
    public void testBadWeightsAreRejected() throws Exception
    {
        String a = "<layerWeights name=\"a\">1 2 3\n4 5 6</layerWeights>", o = "<layerWeights name=\"o\">1 2 3</layerWeights>";
        String[][] cases = {
            {a, "no weights for layer 'o'"},
            {a + o + o.replace("\"o\"", "\"x\""), "[x]"},
            {a + o.replace("1 2 3", "1 2 3\n4 5 6"), "'o' has 1 neurons, but there are 2 lines"},
            {a.replace("4 5 6", "4 5") + o, "layer 'a', neuron (0,1): there are 2 weights, but the neuron has 3"},
            {a.replace("4 5 6", "(0,0): 4 5 6") + o, "neuron (0,1): the line is labelled (0,0)"},
            {a.replace("4 5 6", "4 five 6") + o, "neuron (0,1): 'five' is not a number"}};
        for(String[] c: cases){
            try {
                new Net(config(net(IN, layer("layer", "a", "1x2", "i", ""), layer("output", "o", "1x1", "a", ""), "")
                        .replace("</net>", "<weights>" + c[0] + "</weights></net>")));
                fail("Expected a ConfigurationException: " + c[1]);
            } catch (ConfigurationException e) {
                assertTrue(e.getMessage(), e.getMessage().contains(c[1]));
            }
        }
    }

    @Test
    public void testDivergence() throws Exception
    {
        String xml = net(layer("input", "i", "1x2", null, ""),
                layer("layer", "a", "1x4", "i", "<tf>identity</tf>"),
                layer("output", "o", "1x1", "a", "<tf>identity</tf>"), "<seed>1</seed><eta>50</eta>");
        train(new Net(config(xml)), TrainingResult.DIVERGED);
    }
}
