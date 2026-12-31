package neural2d;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileNotFoundException;
import java.io.FileWriter;
import java.io.IOException;
import java.io.InputStream;
import java.io.PrintWriter;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.concurrent.CountDownLatch;
import neural2d.config.ConfigurationException;
import neural2d.config.NetConfig;
import neural2d.config.SampleConfig;

/**
 *
 * Copyright (c) 2015 Michael C. Whidden
 * @author mwhidden
 */
public class Neural2DJ
{

    private Mode mode = null;
    // While training, save the best weights at most this often
    private static final long CHECKPOINT_INTERVAL_MS = 30000;

    private File nom = null, outputFile = null, logFile = null;
    private InputStream inputs = null;
    private File outputNOM = null;
    private boolean force = false;
    private Net myNet;
    private NetConfig config;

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

        Neural2DJ n = new Neural2DJ();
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
        return "Usage: Neural2DJ train <NOM> <input file> <trained NOM> [--log <file>] [--force|-f]\n"
                + "             Train the network described by the NOM using the\n"
                + "             given input file. The trained network is written to\n"
                + "             the trained NOM file.\n"
                + "             Ctrl-C ends training early and saves the best weights.\n"
                + "           --log writes the error after each pass to a CSV file.\n"
                + "           --force/-f if an output file exists, overwrite it.\n"
                + "        Neural2DJ validate <NOM> <inputs>\n"
                + "             Validates that a trained network produces the target\n"
                + "             outputs using the given input file.\n"
                + "        Neural2DJ run <NOM> <inputs>\n"
                + "             Run a trained network on some inputs.\n";

    }

    private void parseArgs(String[] args) throws ConfigurationException, Net.SampleException
    {
        boolean expectLogFile = false;
        for (String arg : args) {
            if (expectLogFile) {
                logFile = new File(arg);
                expectLogFile = false;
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
            } else if (inputs == null) {
                File inputFile = new File(arg);
                if (arg.equals("-")) {
                    // read inputs from standard in
                    inputs = System.in;
                } else if (!inputFile.exists()
                        || !inputFile.isFile()) {
                    throw new IllegalArgumentException("No such file " + arg);
                } else if (!inputFile.canRead()) {
                    throw new IllegalArgumentException("Input file is not readable: " + arg);
                } else {
                    try {
                        inputs = new FileInputStream(inputFile);
                    } catch (FileNotFoundException ex) {
                        throw new IllegalArgumentException("No such file " + arg);
                    }
                }
            } else if (mode == Mode.TRAIN) {
                switch (arg) {
                    case "--force":
                    case "-f":
                        force = true;
                        break;
                    case "--log":
                        expectLogFile = true;
                        break;
                    default:
                        if (outputFile != null) {
                            throw new IllegalArgumentException("Unexpected argument: " + arg);
                        }
                        outputFile = new File(arg);
                }
            } else {
                throw new IllegalArgumentException("Unexpected argument: " + arg);
            }
        }

        if (inputs == null) {
            throw new IllegalArgumentException("Missing arguments.");
        }
        // Check the output file now, rather than after a long training session.
        if (mode == Mode.TRAIN) {
            if (outputFile == null) {
                throw new IllegalArgumentException("Missing output file for trained NOM.");
            }
            if (expectLogFile) {
                throw new IllegalArgumentException("Missing file name after --log.");
            }
            checkOutputFile("trained NOM", outputFile);
            if (logFile != null) {
                checkOutputFile("log", logFile);
                if (logFile.getAbsoluteFile().equals(outputFile.getAbsoluteFile())) {
                    throw new IllegalArgumentException("The log and the trained NOM must be different files.");
                }
            }
        }

        config = NetConfig.parseConfig(nom);

        myNet = new Net(config);   // Create net, neurons, and connections
        myNet.sampleSet.loadSamples(SampleConfig.parseConfig(inputs,
                mode != Mode.RUN));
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
                    System.err.println("Could not save the best weights so far: " + e.getMessage());
                }
                lastSaved = System.currentTimeMillis();
            }
        }
    }

    private void train() throws Net.SampleException, ConfigurationException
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

        System.out.println("Seed: " + myNet.getSeed());
        try (PrintWriter log = logFile == null ? null
                : new PrintWriter(new FileWriter(logFile), true)) {
            if (log != null) {
                log.println(PassResult.csvHeader());
            }
            TrainingResult result = myNet.train(new ProgressListener(log));
            System.out.println("\n" + result.getMessage());
            PassResult best = myNet.getBestPass();
            if (best != null) {
                System.out.println("Best " + best);
            } else if (result == TrainingResult.DIVERGED) {
                System.out.println("There are no usable weights to save.");
                return;
            }
            System.out.println(result == TrainingResult.SOLVED || best == null
                    ? "Saving weights..." : "Saving weights of the best pass...");
            saveNet();
            if (log != null && log.checkError()) {
                System.err.println("The log '" + logFile + "' could not be written completely.");
            }
        } catch (IOException e) {
            throw new ConfigurationException("Could not write log '" + logFile + "'.", e);
        } finally {
            saved.countDown();
        }
    }

    public void run() throws Net.SampleException, ConfigurationException
    {
        if (mode == Mode.TRAIN) {
            train();
        } else if(mode == Mode.VALIDATE){
            if(myNet.validate()){
                System.out.println("Validation succeeded.");
            } else {
                System.out.println("Validation failed.");
            }
        } else {
            myNet.run();
        }
        System.out.println("Done.");
    }

    private enum Mode
    {

        TRAIN, VALIDATE, RUN
    };
}
