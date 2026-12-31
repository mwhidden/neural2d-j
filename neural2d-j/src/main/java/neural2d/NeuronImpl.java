package neural2d;

import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Copyright Michael C. Whidden 2015
 * @author Michael C. Whidden
 */
public class NeuronImpl implements Neuron
{
    protected double output, gradient;
    protected double netInput; // sum of the weighted inputs, before the transfer function
    // All the input and output connections for this neuron.
    List<Connection> connections;   // the container of Connection records
    Set<Neuron> sourceNeurons;
    protected TransferFunction transferFunction;
    protected Layer layer;
    int row,col; // position of this Neuron in its layer.
    List<Connection> backConnections;

    List<Connection> forwardConnections;
    Connection biasConnection;
    private static final AtomicInteger idSource = new AtomicInteger(1);
    protected final int id;

    protected NeuronImpl(TransferFunction tf,
            Layer layer,
            int row,
            int col)
    {
        this.output = 1.0;
        this.gradient = 0.0;
        this.connections = new ArrayList<>();
        this.transferFunction = tf;
        this.sourceNeurons = new HashSet<>();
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

    // For backprop training
    // The error gradient of a hidden-layer neuron is equal to the derivative
    // of the activation function of the hidden layer evaluated at the
    // net input of the neuron times the sum of the product of the
    // next layer's gradients times their associated weights.
    //
    @Override
    public void calcHiddenGradients(){
        double dow = sumDOW_nextLayer();
        gradient = dow * transferFunction.derivative().transfer(netInput);
    }

    // For backprop training
    // The error gradient of an output-layer neuron is equal to the target (desired)
    // value minus the computed output value, times the derivative of
    // the output-layer activation function evaluated at the neuron's net input.
    //
    @Override
    public void calcOutputGradients(double targetVal){
        double delta = targetVal - output;
        gradient = delta * transferFunction.derivative().transfer(netInput);
    }

    @Override
    public void accept(NetElementVisitor v)
    {
        acceptForward(v);
    }

    /**
     * Like acceptForward(), but traverses the backConnections instead of the
     * forward ones.
     * @param v
     */
    protected void acceptBackward(NetElementVisitor v)
    {
        if(v.visit(this)){
            for(Connection conn: backConnections){
                conn.accept(v);
            }
        }
    }

    /**
     * Like acceptBackward(), but traverses the fwdConnections instead of the
     * backward ones.
     * @param v
     */
    protected void acceptForward(NetElementVisitor v)
    {
        if(v.visit(this)){
            for(Connection conn: forwardConnections){
                conn.accept(v);
            }
        }
    }

    private static class SumDOWVisitor extends NetElementVisitor
    {
        double sum =0.0;

        @Override
        public boolean visit(Connection conn)
        {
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
    public String toString()
    {
        return "Neuron(" + id + ")";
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
        double sum =0.0;

        @Override
        public boolean visit(Connection conn)
        {
            sum += conn.getWeight() * conn.getFromNeuron().getOutput();
            return false;
        }
    }

    // Propagate the net inputs to the outputs
    // To feed forward an individual neuron, we'll sum the weighted inputs, then pass that
    // sum through the transfer function.
    @Override
    public void feedForward(){
        FeedForwardVisitor v = new FeedForwardVisitor();
        acceptBackward(v);

        netInput = v.sum;

        // Shape the output by passing it through the transfer function:
        setOutput(transferFunction.transfer(netInput));
    }

    private class UpdateWeightsVisitor extends NetElementVisitor
    {
        final double eta, alpha, decay, gradient;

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
            double pull = conn == biasConnection ? 0.0 : decay * conn.getWeight();

            double newDeltaWeight =
                    // Individual input, magnified by the gradient and train rate:
                    eta
                    * (fromNeuron.getOutput() * gradient - pull)
                    // Add momentum = a fraction of the previous delta weight;
                    + alpha
                    * oldDeltaWeight;

            conn.setDeltaWeight(newDeltaWeight);
            conn.setWeight(conn.getWeight() + newDeltaWeight);
            return false;
        }
    }


    // For backprop training
    @Override
    public void updateInputWeights(double eta, double alpha, double decay){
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
    public void setOutput(double f)
    {
        this.output = f;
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
    public void setBiasConnection(Connection c)
    {
        addBackConnection(c);
        this.biasConnection = c;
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
