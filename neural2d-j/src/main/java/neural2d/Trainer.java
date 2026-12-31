package neural2d;

import java.util.List;
import java.util.Random;
import java.util.logging.Level;
import neural2d.config.TrainingConfig;
import neural2d.display.OutputFunctionDisplay;

/**
 * @author Michael C. Whidden
 */
class Trainer
{

    // To reduce screen clutter during training, reportEveryNth can be set > 1. When
    // in VALIDATE or TRAINED mode, you'll want to set this to 1 so you can see every
    // result:
    private int reportEveryNth;
    private double eta; // effective eta. May change if dynamicEta is active.
    private double recentAverageError;   // Averaged over recentAverageSmoothingFactor samples
    private double lastPassError = Double.NaN; // Average error during the previous pass
    private double error;                // Overall net error
    private int inputSampleNumber = 0;
    private final TrainingConfig trainingConfig;
    private PassResult bestPass;
    private double bestScore;
    private double[] bestWeights;
    private volatile boolean stopRequested = false;

    public Trainer(TrainingConfig config)
    {
        reportEveryNth = 1;
        error = 1.0;
        recentAverageError = 1.0;
        trainingConfig = config;
        eta = trainingConfig.getEta();
    }

    public String getTrainingStatus()
    {
        StringBuilder result = new StringBuilder();
        // Optionally enable the following line to display the current eta value
        // (in case we're dynamically adjusting it):
        result.append("Sample #").append(inputSampleNumber).append("\n");
        result.append("  Eta=").append(eta).append(" ");

        // Show overall net error for this sample and for the last few samples averaged:
        result.append("net error = ").append(error)
                .append(", running average = ").append(recentAverageError).append("\n");
        return result.toString();

    }

    /**
     * Feed the sample through the net and, if it has target values, measure the
     * error.
     */
    void measure(Net net, Sample sample) throws Neural2DException
    {
        ++inputSampleNumber;
        calculateOverallNetError(net, net.compute(sample), sample);
    }

    // Given the set of target values for the output neurons, calculate
    // overall net error (half the mean of the squared output neuron errors). This
    // updates the .error and .recentAverageError members. If there are no target
    // values, we'll return immediately, leaving the net error == 0.
    //
    private void calculateOverallNetError(Net net, Matrix output, Sample sample) throws Net.SampleException
    {
        int smoothingFactor = trainingConfig.getRecentAverageSmoothingFactor();
        error = 0.0;

        // Return if there are no known target values:
        if (sample.getTargetVals() == null) {
            return;
        }

        error = getSampleError(net, output, sample) + getRegularizationError(net);

        // Implement a recent average measurement -- average the net errors over N samples:
        recentAverageError
                = (recentAverageError * smoothingFactor + error)
                / (smoothingFactor + 1.0);
    }

    private double getSampleError(Net net, Matrix output, Sample sample) throws Net.SampleException
    {
        net.checkTargetSize(sample.getTargetVals());
        return getHalfMeanSquare(output, sample.getTargetVals());
    }

    // The error term for the size of the weights. It doesn't depend on the sample.
    private double getRegularizationError(Net net)
    {
        double lambda = trainingConfig.getLambda();

        // Regularization calculations -- if this experiment works, calculate the sum of weights
        // on the fly during backprop to see if that is better performance.
        // This adds an error term calculated from the sum of squared weights. This encourages
        // the net to find a solution using small weight values, which can be helpful for
        // multiple reasons.
        if (lambda == 0.0) {
            return 0.0;
        }
        double sqWeight = net.executeCommand(new Layer.AccumulateForwardWeights());
        return (sqWeight * lambda) / (2.0 * net.getNumWeights());
    }

    private static double getHalfMeanSquare(Matrix output, Matrix targets)
    {
        double sqSum = 0.0, delta;
        for (int r = 0; r < output.getNumRows(); r++) {
            for (int c = 0; c < output.getNumColumns(); c++) {
                delta = targets.get(r, c) - output.get(r, c);
                sqSum += (delta * delta);
            }
        }
        return sqSum / (2.0 * output.getNumRows() * output.getNumColumns());
    }

    // Calculate a new eta parameter by comparing the average net error during the
    // latest pass through the samples with that of the pass before it. Whole passes
    // are compared because the error of any single sample says little about progress.
    //
    private double adjustedEta(double passError)
    {
        double thresholdUp = 0.01;        // Ignore error increases less than this fraction
        double factorUp = 1.02;           // Factor to incrementally increase eta
        double factorDown = 0.7;          // Factor to decrease eta
        double maxEta = Math.max(1.0, trainingConfig.getEta());

        // The comparison is false for the first pass, when lastPassError is NaN
        if (passError > lastPassError * (1.0 + thresholdUp)) {
            eta = factorDown * eta;
        } else if (passError < lastPassError) {
            eta = Math.min(maxEta, factorUp * eta);
        }
        lastPassError = passError;

        return eta;
    }

    // Backprop and update all weights
    // Here is where the weights are updated. This is called after every training
    // sample. The outputs of the neural net are compared to the target output
    // values, and the differences are used to adjust the weights in all the
    // connections for all the neurons.
    void backProp(Net net, Sample sample)
    {
        if (Neural2D.LOG.isLoggable(Level.FINEST)) {
            Neural2D.LOG.finest("Beginning back prop training");
        }

        // Calculate output and hidden layer gradients. Skip input, and bias
        // layers. Have to process the layers in backward order, so don't
        // parallelize the layer traversal.
        net.accept(new CalculateGradientsVisitor(sample));

        // For all layers from outputs to first hidden layer, in reverse order,
        // update connection weights for regular neurons. Skip the udpate in
        // convolution layers.
        // Regularization: this is the derivative of the error term that is added in
        // getRegularizationError(). It's scaled by the number of outputs because the
        // output gradients aren't divided by that number either.
        Matrix targets = sample.getTargetVals();
        double decay = trainingConfig.getLambda()
                * targets.getNumRows() * targets.getNumColumns() / net.getNumWeights();
        net.accept(new InputWeightsVisitor(eta, trainingConfig.getAlpha(), decay));
    }

    boolean validate(Net net, SampleSet samples) throws Neural2DException
    {
        Evaluation evaluation = evaluate(net, samples.getSamples());
        double average = evaluation.error + getRegularizationError(net);
        if (!Double.isNaN(evaluation.accuracy)) {
            Neural2D.LOG.info("Correct: " + Math.round(evaluation.accuracy * 1000.0) / 10.0 + "%");
        }
        Neural2D.LOG.info("Average error = " + average + ", threshold = "
                + trainingConfig.getErrorThreshold());
        return average <= trainingConfig.getErrorThreshold();
    }

    TrainingResult train(Net net, SampleSet samples, Random rand, OutputFunctionDisplay disp,
            PassResult.Listener listener) throws Neural2DException
    {
        reportEveryNth = trainingConfig.getReportEveryNth();
        if (samples.getSamples().isEmpty()) {
            throw new Net.SampleException("There are no samples to train with.");
        }
        bestPass = null;
        bestWeights = null;
        samples.holdBack(trainingConfig.getTestFraction(), rand);

        TrainingResult result = trainPasses(net, samples, rand, disp, listener);
        if (result != TrainingResult.SOLVED && bestWeights != null) {
            restoreBestWeights(net);
        }
        if (disp != null) {
            disp.recalculate();
        }
        return result;
    }

    private TrainingResult trainPasses(Net net, SampleSet sampleSet, Random rand,
            OutputFunctionDisplay disp, PassResult.Listener listener) throws Neural2DException
    {
        List<Sample> samples = sampleSet.getSamples();
        int maxPasses = trainingConfig.repeatInputSamples() ? trainingConfig.getMaxPasses() : 1;

        for (int pass = 1; maxPasses == 0 || pass <= maxPasses; pass++) {
            if (trainingConfig.shuffleInputSamples()) {
                // Provide rand for shuffling so we can have reproducible
                // results if a seed was specified.
                sampleSet.shuffle(rand);
            }
            double passError = 0.0;
            for (Sample sample : samples) {
                if (stopRequested) {
                    return TrainingResult.STOPPED;
                }
                measure(net, sample);
                passError += error;
                backProp(net, sample);
                if (inputSampleNumber % reportEveryNth == 0) {
                    net.reportResults(sample, disp);
                }
            }
            passError /= samples.size();

            // Measure again with the weights as they are now. passError was
            // measured while they were still changing.
            Evaluation train = evaluate(net, samples);
            Evaluation test = evaluate(net, sampleSet.getTestSamples());
            double trainError = train.error + getRegularizationError(net);

            if (Double.isNaN(passError + trainError) || Double.isInfinite(passError + trainError)) {
                return TrainingResult.DIVERGED;
            }

            // How the net does on samples it hasn't seen matters most, if we know it.
            double score = sampleSet.getTestSamples().isEmpty() ? trainError : test.error;
            boolean best = bestPass == null || score < bestScore;
            PassResult passResult = new PassResult(pass, train.error, train.accuracy,
                    test.error, test.accuracy, eta, best);
            if (best) {
                bestPass = passResult;
                bestScore = score;
                saveBestWeights(net);
            }
            if (listener != null) {
                listener.passFinished(passResult);
            }

            if (recentAverageError < trainingConfig.getErrorThreshold()
                    && trainError < trainingConfig.getErrorThreshold()) {
                return TrainingResult.SOLVED;
            }

            // Adjust eta if dynamic eta adjustment is enabled:
            if (trainingConfig.isDynamicEta()) {
                eta = adjustedEta(passError);
            }
        }
        return TrainingResult.PASS_LIMIT;
    }

    void stop()
    {
        stopRequested = true;
    }

    PassResult getBestPass()
    {
        return bestPass;
    }

    private void saveBestWeights(Net net)
    {
        if (bestWeights == null) {
            bestWeights = new double[net.getNumConnections()];
        }
        net.accept(new NetElementVisitor()
        {
            private int idx = 0;

            @Override
            public boolean visit(Connection conn)
            {
                bestWeights[idx++] = conn.getWeight();
                return false;
            }
        });
    }

    private void restoreBestWeights(Net net)
    {
        net.accept(new NetElementVisitor()
        {
            private int idx = 0;

            @Override
            public boolean visit(Connection conn)
            {
                conn.setWeight(bestWeights[idx++]);
                return false;
            }
        });
    }

    private static class Evaluation
    {
        double error = Double.NaN;    // average, without the regularization term
        double accuracy = Double.NaN; // fraction that is classified correctly
    }

    // Measure the net with its current weights. Doesn't change any statistics.
    private Evaluation evaluate(Net net, List<Sample> samples) throws Neural2DException
    {
        Evaluation result = new Evaluation();
        if (samples.isEmpty()) {
            return result;
        }
        double sum = 0.0;
        int correct = 0;
        for (Sample sample : samples) {
            sum += getSampleError(net, net.compute(sample), sample);
            if (net.isClassifier() && net.isCorrect(sample)) {
                correct++;
            }
        }
        result.error = sum / samples.size();
        if (net.isClassifier()) {
            result.accuracy = (double) correct / samples.size();
        }
        return result;
    }

    // The average error over the samples, using the current weights
    double averageError(Net net, List<Sample> samples) throws Neural2DException
    {
        return evaluate(net, samples).error + getRegularizationError(net);
    }

    private static class InputWeightsVisitor extends NetElementVisitor
    {

        private final double eta, alpha, decay;

        public InputWeightsVisitor(double eta, double alpha, double decay)
        {
            this.decay = decay;
            this.eta = eta;
            this.alpha = alpha;
        }

        @Override
        public boolean visit(Layer layer)
        {
            switch (layer.getLayerType()) {
                case INPUT:
                case BIAS:
                    break;
                default:
                    if (!layer.isConvolutionLayer()) {
                        if (Neural2D.LOG.isLoggable(Level.FINEST)) {
                            Neural2D.LOG.finest("Updating the weight for connections into layer " + layer.getName());
                        }

                        layer.executeCommand(new InputWeightsCommand(eta, alpha, decay));
                    }
            }
            return false; //don't deepen
        }

        @Override
        public NetElementVisitor.Direction getDirection()
        {
            // gradients are calculated from output layer toward input layer.
            return NetElementVisitor.Direction.BACKWARD;
        }
    }

    private static class InputWeightsCommand implements Command<Neuron, Double>
    {

        private final double eta;
        private final double alpha;
        private final double decay;

        public InputWeightsCommand(double eta, double alpha, double decay)
        {
            this.decay = decay;
            this.eta = eta;
            this.alpha = alpha;
        }

        @Override
        public Command.DoubleResult execute(Neuron n)
        {
            n.updateInputWeights(eta, alpha, decay);
            return new Command.DoubleResult(0.0);
        }

        @Override
        public boolean canParallelize()
        {
            return true;
        }
    }


    private static class CalculateGradientsVisitor extends NetElementVisitor
    {

        private final Sample sample;

        public CalculateGradientsVisitor(Sample sample)
        {
            this.sample = sample;
        }

        @Override
        public boolean visit(Layer layer)
        {
            switch (layer.getLayerType()) {
                case INPUT:
                case BIAS:
                    break;
                default:
                    if (Neural2D.LOG.isLoggable(Level.FINEST)) {
                        Neural2D.LOG.finest("Calculate gradients for layer " + layer.getName());
                    }
                    layer.executeCommand(layer.getCalculateGradientsCommand(sample.getTargetVals()));
            }
            return false; //don't deepen
        }

        @Override
        public NetElementVisitor.Direction getDirection()
        {
            // gradients are calculated from output layer toward input layer.
            return NetElementVisitor.Direction.BACKWARD;
        }
    }

}
