package neural2d.config;

import java.io.DataInputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.net.MalformedURLException;
import java.net.URL;
import java.util.ArrayList;
import java.util.List;
import neural2d.Matrix;
import static neural2d.Neural2D.LOG;
import neural2d.Sample;
import neural2d.Sample.ImageData;
import org.w3c.dom.Document;
import org.w3c.dom.Node;

/**
 * <p>
 *
 * <p>
 *
 * <p>
 * Copyright (c) 2015 Michael C. Whidden
 *
 * @author Michael C. Whidden
 */
public class SampleConfig extends XMLConfig
{
    int inRows, inColumns, outRows, outColumns;
    List<Sample> samples = new ArrayList<>();
    private final static String dtd = "<?xml version=\"1.0\"?>\n"
            + "<!DOCTYPE sampleSet [\n"
            + "<!ELEMENT sampleSet ((inputSize|targetSize?|samples)*)>\n"
            + "<!ELEMENT samples ((sample)*)>\n"
            + "<!ELEMENT sample ((input,target?)|(target,input))>\n"
            + "<!ELEMENT input (#PCDATA|img)*>\n"
            + "<!ELEMENT img EMPTY>\n"
            + "<!ATTLIST img src CDATA #REQUIRED>\n"
            + "<!ELEMENT target (#PCDATA)>\n"
            + "<!ELEMENT inputSize (#PCDATA)>\n"
            + "<!ELEMENT targetSize (#PCDATA)>\n"
            + "]>\n";

    public static SampleConfig parseConfig(String configFilename, boolean needsTargets) throws ConfigurationException
    {
        return parseConfig(new File(configFilename), needsTargets);
    }

    public static SampleConfig parseConfig(File f, boolean needsTargets) throws ConfigurationException
    {
        Document dom = getDocument(f, dtd);

        return new SampleConfig(dom.getDocumentElement(), needsTargets);
    }

    public static SampleConfig parseConfig(InputStream is, boolean needsTargets) throws ConfigurationException
    {
        Document dom = getDocument(is, dtd);

        return new SampleConfig(dom.getDocumentElement(), needsTargets);
    }

    private SampleConfig(Node parentNode, boolean needsTargets) throws ConfigurationException
    {
        List<Node> samplesNodes = new ArrayList<>();
        for (Node node : getChildElements(parentNode)) {
            String content;
            int twoNums[];
            switch (node.getNodeName()) {
                case "inputSize":
                case "targetSize":
                    boolean input = node.getNodeName().charAt(0) == 'i';
                    content = getNodeContent(node);
                    try {
                        twoNums = extractTwoNums(content);
                    } catch (NumberFormatException e) {
                        throw new ConfigurationException("Bad ROWSxCOLUMNS format in config file. " + content);
                    }
                    if (input) {
                        inRows = twoNums[0];
                        inColumns = twoNums[1];
                    } else {
                        outRows = twoNums[0];
                        outColumns = twoNums[1];
                    }
                    break;
                case "samples":
                    samplesNodes.add(node);
                    break;
                default:
                    // Ignore unknown tags
                    LOG.warning("Unknown tag " + node.getNodeName()
                            + " ignored in input file.");
            }
        }
        if (samplesNodes.isEmpty()) {
            throw new ConfigurationException("Input file has no sample data.");
        }
        // in and out sizes will be valid at this point
        for (Node node : samplesNodes) {
            parseSamples(node);
        }

        for (Sample sample : samples) {
            if (sample.getTargetVals() == null && needsTargets) {
                throw new ConfigurationException("All samples must have target values in training and validation modes).");
            }
        }
    }

    private void parseSamples(Node parentNode) throws ConfigurationException
    {
        for (Node node : getChildElements(parentNode)) {
            switch (node.getNodeName()) {
                case "sample":
                    parseSample(node);
                    break;
                default:
                    // Ignore unknown tags
                    LOG.warning("Unknown tag " + node.getNodeName()
                            + " ignored in input file.");
            }
        }
    }

    private void parseSample(Node parentNode) throws ConfigurationException
    {
        Matrix in = null, out = null;
        ImageData img = null;
        for (Node node : getChildElements(parentNode)) {
            switch (node.getNodeName()) {
                case "input":
                    img = parseImage(node);

                    if (img == null) {
                        in = new Matrix(inRows, inColumns);
                        in.load(MatrixConfig.parse(getNodeContent(node), inRows, inColumns));
                    }
                    break;
                case "target":
                    out = new Matrix(outRows, outColumns);
                    out.load(MatrixConfig.parse(getNodeContent(node), outRows, outColumns));
                    break;
                default:
                    // Ignore unknown tags
                    LOG.warning("Unknown tag " + node.getNodeName()
                            + " ignored in input file.");

            }
        }
        if ((in == null && img == null)) {
            throw new ConfigurationException("input values must be supplied for all samples.");
        } else if (img == null) {
            samples.add(Sample.createSample(in, out));
        } else {
            samples.add(Sample.createSample(img, out));
        }
    }

    private ImageData parseImage(Node parentNode) throws ConfigurationException
    {
        // See if the input node has an image in it.
        for (Node node : getChildElements(parentNode)) {
            switch (node.getNodeName()) {
                case "img":
                    String file = getAttribute(node, "src");
                    try {
                        ImageData img;
                        try (InputStream is = new URL(file).openStream()) {
                            img = readBMP(is, file);
                        }
                        // Sizes are always rows x columns
                        if(img.getNumRows() != inRows
                                || img.getNumColumns() != inColumns){
                            throw new ConfigurationException("Image file '" + file + "' dimensions do not match size of input layer.");
                        }
                        return img;
                    } catch (MalformedURLException ex) {
                        throw new ConfigurationException("Image file '" + file + "' could not be loaded.", ex);
                    } catch (IOException ex) {
                        throw new ConfigurationException("Image file '" + file + "' could not be loaded.", ex);

                    }
            }
        }
        return null;
    }

    // Read a little-endian integer. Java bytes are signed, so mask them.
    private static int readInt(byte[] b, int idx)
    {
        return (b[idx+3] & 0xff) << 24
                | (b[idx+2] & 0xff) << 16
                | (b[idx+1] & 0xff) << 8
                | (b[idx] & 0xff);
        }

    static ImageData readBMP(InputStream is, String filename) throws IOException
    {
        DataInputStream in = new DataInputStream(is);
        byte info[] = new byte[54];
        in.readFully(info);

        if (info[0] != 'B' || info[1] != 'M') {
            throw new IOException("Invalid BMP file '"
                    + filename + "'");
        }

        int dataOffset = readInt(info, 10);

        // Verify that the file contains 24 bits (3 bytes) per pixel (red, green blue at 8 bits each):

        int pixelDepth = (info[29] & 0xff) << 8 | (info[28] & 0xff);
        if (pixelDepth != 24 || readInt(info, 30) != 0) {
            throw new IOException("BMP file '" + filename + "' is not uncompressed with 24 bits per pixel");
        }

        int width = readInt(info, 18);
        int height = readInt(info, 22);

        // Rows are stored from bottom to top, unless the height is negative.
        boolean bottomUp = height > 0;
        height = Math.abs(height);
        if (width <= 0 || height <= 0) {
            throw new IOException("BMP file '" + filename + "' has an invalid size");
        }

        // Position the read pointer to the first byte of pixel data:
        for(int i = 54; i < dataOffset; i++){
            in.readByte();
        }
        int rowLen_padded = (width * 3 + 3) & (~3);
        byte[] rowData = new byte[rowLen_padded];
        byte[] imageData = new byte[width * height * 3];
        // Fill the data container with 8-bit data taken from the image data:
        for (int y = 0; y < height; ++y) {
            in.readFully(rowData);
            int idx = (bottomUp ? height - 1 - y : y) * width * 3;
            for (int x = 0; x < width; x++) {
                // BMP pixels are stored in the order blue, green, red.
                imageData[idx++] = rowData[x * 3 + 2]; // Red
                imageData[idx++] = rowData[x * 3 + 1]; // Green
                imageData[idx++] = rowData[x * 3 + 0]; // Blue
            }
        }
        return new ImageData(imageData, height, width);
    }

    public List<Sample> getSamples()
    {
        return samples;
    }
}
