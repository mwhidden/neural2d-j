package neural2d.config;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import neural2d.Connection;
import neural2d.Layer;
import neural2d.LayerType;
import neural2d.Net;
import neural2d.NetElementVisitor;
import neural2d.Neuron;
import org.w3c.dom.Document;
import org.w3c.dom.Element;
import org.w3c.dom.Node;

/**
 * The weights of a trained net. Each layer has a table with a line for each
 * neuron, in the order of the rows and columns of the layer:
 * <pre>
 * &lt;layerWeights name="hidden"&gt;
 *   # bias  input(0,0)  input(0,1)
 *   -1.47   1.63       -1.63
 *   -1.37  -1.54        1.54
 * &lt;/layerWeights&gt;
 * </pre>
 * The line has the weights of the connections to that neuron. The bias is
 * first. Then come the source layers, in the order of the &lt;from&gt; elements,
 * and the neurons of each in the order of their rows and columns.
 * <p>
 * A line may start with the position of its neuron, such as <code>(0,1):</code>.
 * Text after a # is a comment. The input layer and convolution layers have no
 * weights that can be trained, so they aren't listed.
 *
 * <p>
 * Copyright (c) 2015 Michael C. Whidden
 *
 * @author Michael C. Whidden
 */
public class WeightsConfig extends XMLConfig
{
    private static final String INDENT = "            ";

    // The lines of each layer, without comments and blank lines
    private final Map<String, List<String>> layerLines = new LinkedHashMap<>();

    public WeightsConfig(Node parentNode) throws ConfigurationException
    {
        for (Node node : getChildElements(parentNode)) {
            String name = getAttribute(node, "name");
            List<String> lines = new ArrayList<>();
            for (String line : getNodeContent(node).split("\\r?\\n")) {
                line = line.replaceFirst("#.*", "").trim();
                if (!line.isEmpty()) {
                    lines.add(line);
                }
            }
            if (layerLines.put(name, lines) != null) {
                throw new ConfigurationException("layerWeights element for layer '" + name + "' occurs more than once.");
            }
        }
    }

    /**
     * Set the weights of the net.
     *
     * @param net
     * @throws ConfigurationException if there isn't exactly one weight for each
     * connection.
     */
    public void applyTo(Net net) throws ConfigurationException
    {
        Map<Layer, List<Neuron>> trained = getTrainedNeurons(net);
        List<String> unknown = new ArrayList<>(layerLines.keySet());
        for (Layer layer : trained.keySet()) {
            unknown.remove(layer.getName());
        }
        if (!unknown.isEmpty()) {
            throw new ConfigurationException("There are weights for " + unknown
                    + ", but the net has no such layer that can be trained.");
        }

        for (Map.Entry<Layer, List<Neuron>> entry : trained.entrySet()) {
            String name = entry.getKey().getName();
            List<Neuron> neurons = entry.getValue();
            List<String> lines = layerLines.get(name);
            if (lines == null) {
                throw new ConfigurationException("There are no weights for layer '" + name + "'.");
            }
            if (lines.size() != neurons.size()) {
                throw new ConfigurationException("Layer '" + name + "' has " + neurons.size()
                        + " neurons, but there are " + lines.size() + " lines of weights.");
            }
            for (int i = 0; i < lines.size(); i++) {
                setWeights(neurons.get(i), lines.get(i), "Weights of layer '" + name + "', neuron "
                        + position(neurons.get(i)));
            }
        }
    }

    private static void setWeights(Neuron neuron, String line, String where) throws ConfigurationException
    {
        int colon = line.indexOf(':');
        if (colon >= 0) {
            String position = line.substring(0, colon).replaceAll("\\s", "");
            if (!position.equals(position(neuron))) {
                throw new ConfigurationException(where + ": the line is labelled " + position + ".");
            }
            line = line.substring(colon + 1).trim();
        }
        List<Connection> connections = getSortedConnections(neuron);
        String[] weights = line.isEmpty() ? new String[0] : line.split("\\s+");
        if (weights.length != connections.size()) {
            throw new ConfigurationException(where + ": there are " + weights.length
                    + " weights, but the neuron has " + connections.size() + " connections.");
        }
        for (int i = 0; i < weights.length; i++) {
            connections.get(i).setWeight(SampleConfig.parseNumber(weights[i], where));
        }
    }

    private static String position(Neuron neuron)
    {
        return "(" + neuron.getRow() + "," + neuron.getColumn() + ")";
    }

    // The neurons of each layer whose weights are the result of training
    private static Map<Layer, List<Neuron>> getTrainedNeurons(Net net)
    {
        final Map<Layer, List<Neuron>> result = new LinkedHashMap<>();
        net.accept(new NetElementVisitor()
        {
            @Override
            public boolean visit(Layer layer)
            {
                if (layer.getLayerType() == LayerType.BIAS || layer.getLayerType() == LayerType.INPUT
                        || layer.isConvolutionLayer()) {
                    return false;
                }
                List<Neuron> neurons = new ArrayList<>();
                for (int row = 0; row < layer.getNumRows(); row++) {
                    for (int col = 0; col < layer.getNumColumns(); col++) {
                        neurons.add(layer.getNeuron(row, col));
                    }
                }
                result.put(layer, neurons);
                return false;
            }
        });
        return result;
    }

    private static boolean isBias(Connection conn)
    {
        return conn.getFromNeuron().getLayer().getLayerType() == LayerType.BIAS;
    }

    // The connections to the neuron, in the order that is described above
    private static List<Connection> getSortedConnections(Neuron neuron)
    {
        List<Connection> result = new ArrayList<>(neuron.getBackConnections());
        // Connections were made in the order of the <from> elements
        final Map<Layer, Integer> layerOrder = new LinkedHashMap<>();
        for (Connection conn : result) {
            Layer from = conn.getFromNeuron().getLayer();
            if (!layerOrder.containsKey(from)) {
                layerOrder.put(from, isBias(conn) ? -1 : layerOrder.size());
            }
        }
        Collections.sort(result, new Comparator<Connection>()
        {
            @Override
            public int compare(Connection a, Connection b)
            {
                Neuron from = a.getFromNeuron(), other = b.getFromNeuron();
                int result = Integer.compare(layerOrder.get(from.getLayer()), layerOrder.get(other.getLayer()));
                if (result == 0) {
                    result = Integer.compare(from.getRow(), other.getRow());
                }
                return result != 0 ? result : Integer.compare(from.getColumn(), other.getColumn());
            }
        });
        return result;
    }

    /**
     * @param net
     * @return a document with the weights of the net, that can be read by
     * WeightsConfig.
     * @throws ConfigurationException
     */
    static Document createDocument(Net net) throws ConfigurationException
    {
        Document document = XMLConfig.createDocument("weights");
        for (Map.Entry<Layer, List<Neuron>> entry : getTrainedNeurons(net).entrySet()) {
            Element element = document.createElement("layerWeights");
            element.setAttribute("name", entry.getKey().getName());
            element.appendChild(document.createTextNode(toTable(entry.getValue())));
            document.getDocumentElement().appendChild(element);
        }
        return document;
    }

    private static String toTable(List<Neuron> neurons)
    {
        List<List<String>> table = new ArrayList<>();
        List<String> header = null;
        boolean sameSources = true;
        for (Neuron neuron : neurons) {
            List<String> sources = new ArrayList<>(), weights = new ArrayList<>();
            for (Connection conn : getSortedConnections(neuron)) {
                Neuron from = conn.getFromNeuron();
                sources.add(isBias(conn) ? "bias" : from.getLayer().getName() + position(from));
                // toString() is exact: parsing it gives the same number.
                weights.add((conn.getWeight() < 0.0 ? "" : " ") + conn.getWeight());
            }
            if (header == null) {
                header = sources;
            }
            sameSources &= header.equals(sources);
            table.add(weights);
        }

        if (sameSources) {
            header.set(0, "# " + header.get(0));
            table.add(0, header);
        } else {
            // Each neuron sees another part of the source layers
            for (int i = 0; i < neurons.size(); i++) {
                table.get(i).add(0, position(neurons.get(i)) + ":");
            }
        }
        StringBuilder result = new StringBuilder("\n");
        if (!sameSources) {
            result.append(INDENT).append("# (row,column): bias, then the weights from the neurons in its radius\n");
        }
        List<Integer> widths = new ArrayList<>();
        for (List<String> line : table) {
            for (int i = 0; i < line.size(); i++) {
                if (i == widths.size()) {
                    widths.add(0);
                }
                widths.set(i, Math.max(widths.get(i), line.get(i).length()));
            }
        }
        for (List<String> line : table) {
            StringBuilder text = new StringBuilder(INDENT);
            for (int i = 0; i < line.size(); i++) {
                text.append(line.get(i));
                for (int pad = line.get(i).length(); i < line.size() - 1 && pad < widths.get(i) + 2; pad++) {
                    text.append(' ');
                }
            }
            result.append(text).append("\n");
        }
        return result.append("        ").toString();
    }
}
