package neural2d;

import java.awt.GraphicsEnvironment;
import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.concurrent.CountDownLatch;
import java.util.logging.Level;
import java.util.logging.Logger;
import neural2d.config.ConfigurationException;
import neural2d.config.NetConfig;
import neural2d.config.SampleConfig;
import neural2d.display.NetDisplay;
import neural2d.display.OutputFunctionDisplay;

/**
 *
 * Copyright (c) 2015 Michael C. Whidden
 *
 * @author mwhidden
 */
public class Neural2D
{

    public static final Logger LOG = Logger.getLogger(Neural2D.class.getName());

    // While training, save the best weights at most this often
    private static final long CHECKPOINT_INTERVAL_MS = 30000;

    private Mode mode = null;
    private File nom = null, outputFile = null, inputFile = null, logFile = null;
    private boolean force = false, plot = false, model = false;
    private Net myNet;
    private NetConfig config;
    private Long randSeed = null;
    private OutputFunctionDisplay plotDisplay = null;

    // To train the net:
    // Neural2DJ train <NOM> <inputs> <trained NOM>
    // To use a trained on on some input data:
    // Neural2DJ run <NOM> <inputs>
    public static void main(String[] args) throws Exception
    {
        /*
         Perhaps someday generate images of the network...?
         BufferedImage b = new BufferedImage(640, 480, BufferedImage.TYPE_INT_RGB);
         Graphics2D g = b.createGraphics();
         Ellipse2D ell = new Ellipse2D.Double(320, 240, 240, 240);
         g.setColor(Color.red);
         g.fill(ell);
         boolean res = ImageIO.write(b, "bmp", new File("test.bmp"));
         */
        Neural2D n = new Neural2D();
        try {
            n.parseArgs(args);
        } catch (IllegalArgumentException e) {
            System.err.println(e);
            System.err.println(usage());
            System.exit(1);
        }
        n.run();
        System.exit(0);
    }

    public static String usage()
    {
        return "Usage: \n"
                + "     neural2d [options] train <NOM> <inputs> <trained NOM>\n"
                + "          Train the network described by the NOM using the\n"
                + "          given input file. The trained network is written to\n"
                + "          the trained NOM file. Ctrl-C ends training early and\n"
                + "          saves the best weights.\n"
                + "     neural2d [options] validate <NOM> <inputs>\n"
                + "          Validates that a trained network produces the target outputs using\n"
                + "          the given input file.\n"
                + "     neural2d [options] run <NOM> <inputs>\n"
                + "          Run a trained network on some inputs.\n"
                + "     Use - as the name of the input file to read from standard input.\n"
                + "     Options:\n"
                + "        --force/-f   if an output file exists, overwrite it.\n"
                + "        --log=file/-l file\n"
                + "                     write the error after each training pass to a CSV file.\n"
                + "        --seed=seed/-s seed\n"
                + "                     specify an integer seed to the random number generator.\n"
                + "                     This allows a training run to be reliably reproduced.\n"
                + "                     If not provided, the seed in the NOM is used, or else a\n"
                + "                     random one.\n"
                + "        --model/-m   Display the net as a balls-and-sticks model.\n"
                + "        --plot/-p    Plot the function of the net. Valid only for nets with\n"
                + "                     1x1, 1x2 or 2x1 inputs and 1x1 output.\n"
                + "        --verbose/-v verbose output\n"
                + "        --help/-h    display this message\n";
    }

    private void parseArgs(String[] args) throws Neural2DException
    {
        int idx;
        for (idx = 0; idx < args.length; idx++) {
            String arg = args[idx];
            if (arg.startsWith("-") && !arg.equals("-")) {
                if (arg.startsWith("--seed=")) {
                    randSeed = parseSeed(arg.substring(7));
                } else if (arg.equals("-s") || arg.equals("--seed")) {
                    randSeed = parseSeed(getOptionValue(args, ++idx));
                } else if (arg.startsWith("--log=")) {
                    logFile = new File(arg.substring(6));
                } else if (arg.equals("-l") || arg.equals("--log")) {
                    logFile = new File(getOptionValue(args, ++idx));
                } else if ("--plot".equals(arg)
                        || "-p".equals(arg)) {
                    plot = true;
                } else if ("--model".equals(arg)
                        || "-m".equals(arg)) {
                    model = true;
                } else if ("--force".equals(arg)
                        || "-f".equals(arg)) {
                    force = true;
                } else if ("--verbose".equals(arg)
                        || "-v".equals(arg)) {
                    LOG.setLevel(Level.ALL);
                    LOG.getParent().getHandlers()[0].setLevel(Level.ALL);
                } else if ("--help".equals(arg)
                        || "-h".equals(arg)) {
                    System.out.println(usage());
                    System.exit(0);
                } else {
                    throw new IllegalArgumentException("Unknown option: " + arg);
                }
            } else if (mode == null) {
                try {
                    mode = Mode.valueOf(arg.toUpperCase());
                } catch (IllegalArgumentException e) {
                    throw new IllegalArgumentException("No such mode: " + arg);
                }
            } else if (nom == null) {
                nom = new File(arg);
                if (!nom.exists()
                        || !nom.isFile()) {
                    throw new IllegalArgumentException("No such file " + arg);
                }
                if (!nom.canRead()) {
                    throw new IllegalArgumentException("NOM file is not readable: " + arg);
                }
            } else if (inputFile == null) {
                inputFile = new File(arg);
                if (arg.equals("-")) {
                    // Will read from standard input
                } else if (!inputFile.exists()
                        || !inputFile.isFile()) {
                    throw new IllegalArgumentException("No such file " + arg);
                } else if (!inputFile.canRead()) {
                    throw new IllegalArgumentException("Input file is not readable: " + arg);
                }
            } else if (mode == Mode.TRAIN) {
                if (outputFile != null) {
                    throw new IllegalArgumentException("Unexpected argument: " + arg);
                } else {
                    outputFile = new File(arg);
                }
            } else {
                throw new IllegalArgumentException("Unexpected argument: " + arg);
            }
        }

        if (mode == null) {
            throw new IllegalArgumentException("mode is required.");
        }
        if (nom == null) {
            throw new IllegalArgumentException("nom file is required.");
        }
        if (inputFile == null) {
            throw new IllegalArgumentException("input file is required.");
        }
        if (mode == Mode.TRAIN) {
            if (outputFile == null) {
                throw new IllegalArgumentException("output file is required in TRAIN mode.");
            }
            checkOutputFile("trained NOM", outputFile);
            if (logFile != null) {
                checkOutputFile("log", logFile);
                if (logFile.getAbsoluteFile().equals(outputFile.getAbsoluteFile())) {
                    throw new IllegalArgumentException("The log and the trained NOM must be different files.");
                }
            }
        } else if (logFile != null) {
            throw new IllegalArgumentException("--log can only be used in TRAIN mode.");
        }

        config = NetConfig.parseConfig(nom);
        // Create net, neurons, and connections
        myNet = randSeed != null ? new Net(config, randSeed) : new Net(config);
        LOG.info("Random seed is " + myNet.getSeed());

        if (plot && !OutputFunctionDisplay.canDisplay(config.getTopologyConfig())) {
            throw new IllegalArgumentException("Only nets with 1x1, 1x2 or 2x1 inputs and 1x1 output can be plotted.");
        }
        if ((plot || model) && GraphicsEnvironment.isHeadless()) {
            LOG.warning("There is no screen, so the plot or model cannot be displayed.");
            plot = model = false;
        }

        // Show a nice 3d view of the net topology
        if (model) {
            NetDisplay nv = new NetDisplay(myNet);
            nv.init();
            nv.startAnimate();
        }
        if (plot) {
            plotDisplay = new OutputFunctionDisplay(myNet);
            plotDisplay.init();
            plotDisplay.startAnimate();
            plotDisplay.recalculate();
        }
    }

    private static String getOptionValue(String[] args, int idx)
    {
        if (idx >= args.length) {
            throw new IllegalArgumentException("Missing value after " + args[idx - 1] + ".");
        }
        return args[idx];
    }

    private static long parseSeed(String seed)
    {
        try {
            return Long.parseLong(seed);
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException("Random seed must be an integer.");
        }
    }

    private void checkOutputFile(String what, File file)
    {
        if (file.exists()) {
            if (!force) {
                throw new IllegalArgumentException("Output file for " + what + " exists '"
                        + file + "'.");
            }
            if (!file.isFile() || !file.canWrite()) {
                throw new IllegalArgumentException("Cannot write to output file for " + what + " '"
                        + file + "'.");
            }
        }
    }

    // Write to a temporary file first, so that the output file is always complete.
    private void saveNet() throws ConfigurationException
    {
        File temp = new File(outputFile.getPath() + ".tmp");
        config.writeTrainedNOM(myNet, temp);
        try {
            Files.move(temp.toPath(), outputFile.toPath(), StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException e) {
            throw new ConfigurationException("Could not write '" + outputFile + "'.", e);
        }
    }

    // Logs each pass, and saves the net now and then in case we get killed.
    private class ProgressListener implements PassResult.Listener
    {
        private final PrintWriter log;
        private long lastSaved = System.currentTimeMillis();

        ProgressListener(PrintWriter log)
        {
            this.log = log;
        }

        @Override
        public void passFinished(PassResult result)
        {
            if (log != null) {
                log.println(result.toCsv());
            }
            // The net has its best weights right now, so there's no need to restore them.
            if (result.best && System.currentTimeMillis() - lastSaved >= CHECKPOINT_INTERVAL_MS) {
                try {
                    saveNet();
                } catch (ConfigurationException e) {
                    LOG.warning("Could not save the best weights so far: " + e.getMessage());
                }
                lastSaved = System.currentTimeMillis();
            }
        }
    }

    private void train(SampleSet samples) throws Neural2DException
    {
        // On Ctrl-C the JVM runs this hook, and exits when it returns. Make it
        // wait until the training thread has saved the net.
        final CountDownLatch saved = new CountDownLatch(1);
        Runtime.getRuntime().addShutdownHook(new Thread()
        {
            @Override
            public void run()
            {
                myNet.stopTraining();
                try {
                    saved.await();
                } catch (InterruptedException e) {
                    // Nothing left to do but exit
                }
            }
        });

        try (PrintWriter log = logFile == null ? null
                : new PrintWriter(new FileWriter(logFile), true)) {
            if (log != null) {
                log.println(PassResult.csvHeader());
            }
            TrainingResult result = myNet.train(samples, plotDisplay, new ProgressListener(log));
            LOG.info(result.getMessage());
            PassResult best = myNet.getBestPass();
            if (best != null) {
                LOG.info("Best " + best);
            } else if (result == TrainingResult.DIVERGED) {
                LOG.info("There are no usable weights to save.");
                return;
            }
            LOG.info(result == TrainingResult.SOLVED || best == null
                    ? "Saving weights..." : "Saving weights of the best pass...");
            saveNet();
            if (log != null && log.checkError()) {
                LOG.warning("The log '" + logFile + "' could not be written completely.");
            }
        } catch (IOException e) {
            throw new ConfigurationException("Could not write log '" + logFile + "'.", e);
        } finally {
            saved.countDown();
        }
    }

    public void run() throws Neural2DException
    {
        SampleSet samples = new SampleSet();
        samples.loadSamples(loadSampleConfig());
        if (mode == Mode.TRAIN) {
            train(samples);
        } else if (mode == Mode.VALIDATE) {
            if (myNet.validate(samples)) {
                LOG.info("Validation succeeded.");
            } else {
                LOG.info("Validation failed.");
            }
        } else {
            myNet.run(samples);
        }
        if (plot || model) {
            System.out.println("Press Enter to exit.");
            try {
                System.in.read();
            } catch (IOException ex) {
                // Just exit
            }
        }
        LOG.info("Done.");
    }

    private SampleConfig loadSampleConfig() throws ConfigurationException
    {
        boolean needsTargets = mode != Mode.RUN;
        if (inputFile.getPath().equals("-")) {
            return SampleConfig.parseConfig(System.in, myNet, needsTargets);
        }
        return SampleConfig.parseConfig(inputFile, myNet, needsTargets);
    }

    private enum Mode
    {

        TRAIN, VALIDATE, RUN
    };
}
