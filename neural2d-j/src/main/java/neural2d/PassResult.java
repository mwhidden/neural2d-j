package neural2d;

/**
 * What the net achieved with the weights it had at the end of one pass through
 * the training samples. Errors are averages over the samples, without the
 * regularization term, so that nets with a different lambda can be compared.
 * Values that don't apply are NaN: the test values if no samples were held
 * back, and the accuracies if the output layer isn't a classifier.
 */
public class PassResult
{
    public final int pass;
    public final double trainError, trainAccuracy;
    public final double testError, testAccuracy;
    public final double eta;      // the learning rate that was used in this pass
    public final boolean best;    // true if no earlier pass did better

    PassResult(int pass, double trainError, double trainAccuracy,
            double testError, double testAccuracy, double eta, boolean best)
    {
        this.pass = pass;
        this.trainError = trainError;
        this.trainAccuracy = trainAccuracy;
        this.testError = testError;
        this.testAccuracy = testAccuracy;
        this.eta = eta;
        this.best = best;
    }

    public static String csvHeader()
    {
        return "pass,train_error,train_accuracy,test_error,test_accuracy,eta";
    }

    public String toCsv()
    {
        return pass + "," + cell(trainError) + "," + cell(trainAccuracy) + ","
                + cell(testError) + "," + cell(testAccuracy) + "," + eta;
    }

    private static String cell(double val)
    {
        return Double.isNaN(val) ? "" : "" + val;
    }

    @Override
    public String toString()
    {
        String s = "pass " + pass + ": training error = " + trainError
                + accuracy(trainAccuracy);
        if(!Double.isNaN(testError)){
            s += ", test error = " + testError + accuracy(testAccuracy);
        }
        return s;
    }

    private static String accuracy(double val)
    {
        return Double.isNaN(val) ? "" : " (" + Math.round(val * 1000.0) / 10.0 + "% correct)";
    }

    /** Is told about each pass as soon as it's finished. */
    public interface Listener
    {
        void passFinished(PassResult result);
    }
}
