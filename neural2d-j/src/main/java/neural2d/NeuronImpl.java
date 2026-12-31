package neural2d;

import java.text.MessageFormat;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.logging.Level;

/**
 * Copyright Michael C. Whidden 2015
 *
 * @author Michael C. Whidden
 */
public abstract class NeuronImpl implements Neuron
{

    // The output of the neuron, after the transfer function is applied.
    protected double output;
    protected double inputSum; // sum of the inputs

    // This is the error gradient for the Neuron.
    // As the weight on a connection changes, the error in the
    // output varies. The gradient is how much we think we may
    // have to change the current output to arrive at the desired
    // output.
    //
    // On an output neuron, if the desired output (after transfer function)
    // is 1.0, and the current output (after transfer function) is -0.5, then
    // the error is 1.5 (because the output is -0.5, and the error is
    // desiredOutput - output). If we  were to infinitesimally change the
    // input, the gradient is the rate of change in the error, which is just
    // the derivative(slope) of the transfer function evaluated at the input.
    // Again, if the input changed by d, the new output is approximated by
    // tf(input) + d*tf'(input). The gradient is this change in the output,
    // which is the d*tf'(input) term.
    //
    // The idea for hidden neurons is the similar, but more complex.
    // Each hidden neuron contributes its output to one or more neurons
    // in the next forward layer. Its contribution is summed with the
    // outputs of one or more other neurons as well. We need to define
    // how much a change in the output of this neuron's will impact the
    // errors in the neurons in the next layer.
    // So we look at each neuron that this neuron are feeds into, and determine
    // the error in that forward neuron's output.
    //
    // See calcGradient
    protected double gradient;

    // All the input and output connections for this neuron.
    protected final TransferFunction transferFunction;
    protected final Layer layer;
    protected final int row, col; // position of this Neuron in its layer.
    protected final List<Connection> backConnections;

    protected final List<Connection> forwardConnections;
    private static final AtomicInteger idSource = new AtomicInteger(1);
    protected final int id;

    protected NeuronImpl(TransferFunction tf,
            Layer layer,
            int row,
            int col)
    {
        this.output = 1.0;
        this.inputSum = 0.0;
        this.gradient = 0.0;
        this.transferFunction = tf;
        this.layer = layer;
        this.row = row;
        this.col = col;
        this.id = idSource.getAndIncrement();
        this.backConnections = new ArrayList<>();
        this.forwardConnections = new ArrayList<>();
    }

    @Override
    public double getGradient()
    {
        return gradient;
    }

    /**
     *
     * @return the layer in which this Neuron resides.
     */
    @Override
    public Layer getLayer()
    {
        return layer;
    }



    @Override
    public void accept(NetElementVisitor v)
    {
        acceptForward(v);
    }

    @Override
    public List<Connection> getBackConnections()
    {
        return Collections.unmodifiableList(backConnections);
    }

    /**
     * Like acceptForward(), but traverses the backConnections instead of the
     * forward ones.
     *
     * @param v
     */
    protected void acceptBackward(NetElementVisitor v)
    {
        if (v.visit(this)) {
            for (Connection conn : backConnections) {
                conn.accept(v);
            }
        }
    }

    /**
     * Like acceptBackward(), but traverses the fwdConnections instead of the
     * backward ones.
     *
     * @param v
     */
    protected void acceptForward(NetElementVisitor v)
    {
        if (v.visit(this)) {
            for (Connection conn : forwardConnections) {
                conn.accept(v);
            }
        }
    }

    /*
     * Calculate the product of the connection weight and the
     * target node gradient. This is the 2nd part of the gradient
     * formula for the gradient.
     */
    private static class SumDOWVisitor extends NetElementVisitor
    {

        double sum = 0.0;

        @Override
        public boolean visit(Neuron n)
        {
            return true;
        }

        @Override
        public boolean visit(Connection conn)
        {
            if (Neural2D.LOG.isLoggable(Level.FINEST)) {
                Neural2D.LOG.finest(MessageFormat.format("DOW contribution from {0} to {1} is "
                        + "{2} x {3} = {4}",
                        conn.getFromNeuron().getName(),
                        conn.getToNeuron().getName(),
                        conn.getWeight(),
                        conn.getToNeuron().getGradient(),
                        conn.getWeight() * conn.getToNeuron().getGradient()));
            }

            sum += conn.getWeight() * conn.getToNeuron().getGradient();
            return false;
        }
    }

    // Used in hidden layer backprop training
    protected double sumDOW_nextLayer()
    {
        SumDOWVisitor v = new SumDOWVisitor();
        accept(v);
        return v.sum;
    }

    @Override
    public boolean hasForwardConnections()
    {
        return !forwardConnections.isEmpty();
    }

    @Override
    public boolean hasBackConnections()
    {
        return !backConnections.isEmpty();
    }

    @Override
    public int getNumForwardConnections()
    {
        return forwardConnections.size();
    }

    @Override
    public int getNumBackConnections()
    {
        return backConnections.size();
    }

    @Override
    public boolean isForwardConnectedTo(Neuron n)
    {
        IsForwardConnectedVisitor v = new IsForwardConnectedVisitor(n);
        accept(v);
        return v.isConnected;
    }

    @Override
    public String toString()
    {
        return "Neuron(" + id + ")";
    }

    private class IsForwardConnectedVisitor extends NetElementVisitor
    {
        boolean isConnected = false;
        private final Neuron toNeuron;

        public IsForwardConnectedVisitor(Neuron toNeuron)
        {
            this.toNeuron = toNeuron;
        }

        @Override
        public boolean visit(Connection conn)
        {
            if(!isConnected){
                if(conn.getToNeuron() == toNeuron){
                    isConnected = true;
                }
            }
            return false;
        }
    }

    private static class DebugVisitor extends NetElementVisitor
    {

        StringBuilder buff = new StringBuilder();

        @Override
        public boolean visit(Connection conn)
        {
            buff.append(conn);
            return false;
        }
    }

    public String debugShowFwdNet()
    {
        DebugVisitor v = new DebugVisitor();
        accept(v);
        return v.buff.toString();
    }

    public String debugShowBackNet()
    {
        DebugVisitor v = new DebugVisitor();
        acceptBackward(v);
        return v.buff.toString();
    }

    private static class FeedForwardVisitor extends NetElementVisitor
    {

        double sum = 0.0;
        private final boolean finest = Neural2D.LOG.isLoggable(Level.FINEST);

        @Override
        public boolean visit(Connection conn)
        {
            sum += conn.getWeight() * conn.getFromNeuron().getOutput();
            if (finest) {
                Neural2D.LOG.finest(MessageFormat.format("- Neuron {0} contributes weight {1} x output {2} = {3} to Neuron {4}",
                        conn.getFromNeuron().getName(),
                        conn.getWeight(),
                        conn.getFromNeuron().getOutput(),
                        conn.getWeight() * conn.getFromNeuron().getOutput(),
                        conn.getToNeuron().getName()));
            }
            return false;
        }
    }

    // Propagate the net inputs to the outputs
    // To feed forward an individual neuron, we'll sum the weighted inputs, then pass that
    // sum through the transfer function.
    @Override
    public void feedForward()
    {
        FeedForwardVisitor v = new FeedForwardVisitor();
        acceptBackward(v);

        // Shape the output by passing it through the transfer function:
        inputSum = v.sum;
        output = transferFunction.transfer(v.sum);
    }

    @Override
    public String getName()
    {
        return "" + id;
    }

    private static class UpdateWeightsVisitor extends NetElementVisitor
    {

        private final double eta, alpha, decay, gradient;

        public UpdateWeightsVisitor(double eta, double alpha, double decay, double gradient)
        {
            this.decay = decay;
            this.eta = eta;
            this.alpha = alpha;
            this.gradient = gradient;
        }

        @Override
        public boolean visit(Connection conn)
        {
            Neuron fromNeuron = conn.getFromNeuron();
            double oldDeltaWeight = conn.getDeltaWeight();

            // Regularization pulls weights toward zero, but not bias weights:
            double pull = fromNeuron instanceof BiasNeuron ? 0.0 : decay * conn.getWeight();

            // Note: Heaton Research calls "fromNeuron*getOutput()" the "gradient",
            // and calls our "gradient" a "node delta" or "layer delta".
            double newDeltaWeight
                    = // Individual input, magnified by the gradient and train rate:
                    eta
                    * (fromNeuron.getOutput() * gradient - pull)
                    // Add momentum = a fraction of the previous delta weight;
                    + alpha
                    * oldDeltaWeight;

            if (Neural2D.LOG.isLoggable(Level.FINEST)) {
                Neural2D.LOG.finest(MessageFormat.format("Updating connection weight from "
                        + "neuron {0} to neuron {1}. Weight {2}, previous delta weight is {3} "
                        + " gradient of neuron {1} is {4}. Output from {0} is {5}. "
                        + " delta weight is eta({6}) * ({5} * {4} - {10}) + alpha({7}) * {3} = {8}."
                        + " New weight is {9}.",
                        fromNeuron.getName(),
                        conn.getToNeuron().getName(),
                        conn.getWeight(),
                        oldDeltaWeight,
                        gradient,
                        fromNeuron.getOutput(),
                        eta,
                        alpha,
                        newDeltaWeight,
                        conn.getWeight() + newDeltaWeight,
                        pull));
            }
            conn.setDeltaWeight(newDeltaWeight);
            conn.setWeight(conn.getWeight() + newDeltaWeight);
            return false;
        }
    }

    // For backprop training
    @Override
    public void updateInputWeights(double eta, double alpha, double decay)
    {
        // The weights to be updated are the weights from the neurons in the
        // preceding layer (the source layer) to this neuron:
        UpdateWeightsVisitor v = new UpdateWeightsVisitor(eta, alpha, decay, gradient);
        acceptBackward(v);
    }

    @Override
    public double getOutput()
    {
        return output;
    }

    @Override
    public void setGradient(double f)
    {
        this.gradient = f;
    }

    @Override
    public void addBackConnection(Connection c)
    {
        backConnections.add(c);
    }

    @Override
    public void addForwardConnection(Connection c)
    {
        forwardConnections.add(c);
    }

    @Override
    public int getColumn()
    {
        return col;
    }

    @Override
    public int getRow()
    {
        return row;
    }

}
