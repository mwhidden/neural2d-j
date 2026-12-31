package neural2d.config;

import java.io.BufferedReader;
import java.io.DataInputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Pattern;
import neural2d.Matrix;
import neural2d.Net;
import neural2d.Sample;
import neural2d.Sample.ImageData;

/**
 * Reads samples from a plain text file:
 * <pre>
 * # Two inputs, one target
 * -1 -1 | -1
 * -1  1 |  1
 * </pre>
 * A sample has the input values, a bar, and the target values. The bar and the
 * targets are optional when running a net. The net determines how many values
 * there must be.
 * <p>
 * Each sample starts on a new line. It may continue on the next lines, but not
 * after a blank line. If a layer has several rows and columns, its values are
 * either on one line, or on one line per row.
 * <p>
 * Instead of values, the input may be <code>image: path</code>. The path is
 * relative to the sample file, and it may be a URL.
 * <p>
 * Values are separated by spaces, tabs or commas. A # starts a comment.
 *
 * <p>
 * Copyright (c) 2015 Michael C. Whidden
 *
 * @author Michael C. Whidden
 */
public class SampleConfig
{
    private static final String IMAGE = "image:";
    private static final Pattern COMMENT = Pattern.compile("(^|\\s)#.*");
    private static final Pattern SEPARATOR = Pattern.compile("[\\s,]+");
    // At least two letters, because C: is a drive
    private static final Pattern URL_PREFIX = Pattern.compile("[A-Za-z]{2,}:.*");

    private final List<Sample> samples = new ArrayList<>();
    private final int[] inputSize, targetSize;
    private final boolean needsTargets;
    private final File directory; // that image paths are relative to

    /**
     * @param f
     * @param net that the samples are for
     * @param needsTargets if true, each sample must have target values.
     * @return
     * @throws ConfigurationException
     */
    public static SampleConfig parseConfig(File f, Net net, boolean needsTargets) throws ConfigurationException
    {
        try (InputStream is = new FileInputStream(f)) {
            return new SampleConfig(is, f.getAbsoluteFile().getParentFile(), net, needsTargets);
        } catch (IOException e) {
            throw new ConfigurationException("Could not read sample file '" + f.getPath() + "'.", e);
        } catch (ConfigurationException e) {
            throw new ConfigurationException("Error in sample file '" + f.getPath() + "'. " + e.getMessage(), e);
        }
    }

    public static SampleConfig parseConfig(InputStream is, Net net, boolean needsTargets) throws ConfigurationException
    {
        try {
            return new SampleConfig(is, null, net, needsTargets);
        } catch (IOException e) {
            throw new ConfigurationException("Could not read the samples.", e);
        }
    }

    private SampleConfig(InputStream is, File directory, Net net, boolean needsTargets)
            throws ConfigurationException, IOException
    {
        this.directory = directory;
        this.inputSize = net.getInputSize();
        this.targetSize = net.getOutputSize();
        this.needsTargets = needsTargets;

        BufferedReader reader = new BufferedReader(new InputStreamReader(is, StandardCharsets.UTF_8));
        PartialSample current = null;
        String line;
        for (int lineNum = 1; (line = reader.readLine()) != null; lineNum++) {
            if (lineNum == 1 && line.startsWith("\uFEFF")) {
                line = line.substring(1); // Some editors mark UTF-8 files like this
            }
            boolean blank = line.trim().isEmpty();
            line = COMMENT.matcher(line).replaceFirst("").trim();
            if (line.isEmpty() && !blank) {
                continue; // just a comment
            }
            if (current != null && (blank || current.endsBefore(line))) {
                samples.add(current.finish());
                current = null;
            }
            if (!blank) {
                if (current == null) {
                    current = new PartialSample(lineNum);
                }
                current.addLine(line, lineNum);
            }
        }
        if (current != null) {
            samples.add(current.finish());
        }
        if (samples.isEmpty()) {
            throw new ConfigurationException("There are no samples.");
        }
    }

    public List<Sample> getSamples()
    {
        return samples;
    }

    // A sample that we may not have seen all lines of yet
    private class PartialSample
    {
        private final int firstLine;
        private final Values input = new Values("input", inputSize);
        private Values targets = null;
        private ImageData image = null;

        PartialSample(int firstLine)
        {
            this.firstLine = firstLine;
        }

        // Does the line belong to the next sample?
        boolean endsBefore(String line)
        {
            if (targets != null) {
                return targets.isFull() || line.contains("|");
            }
            return (image != null || input.isFull()) && !line.startsWith("|");
        }

        void addLine(String line, int lineNum) throws ConfigurationException
        {
            if (line.startsWith("<")) {
                throw new ConfigurationException("Line " + lineNum
                        + ": samples must be plain text, such as '0 1 | 1', not XML.");
            }
            if (targets != null) {
                targets.addLine(line, lineNum);
                return;
            }
            int bar = line.indexOf('|');
            String first = (bar < 0 ? line : line.substring(0, bar)).trim();
            if (first.startsWith(IMAGE)) {
                if (!input.isEmpty()) {
                    throw new ConfigurationException("Line " + lineNum
                            + ": a sample can't have both input values and an image.");
                }
                image = loadImage(first.substring(IMAGE.length()).trim(), lineNum);
            } else {
                input.addLine(first, lineNum);
            }
            if (bar >= 0) {
                targets = new Values("target", targetSize);
                targets.addLine(line.substring(bar + 1).trim(), lineNum);
            }
        }

        Sample finish() throws ConfigurationException
        {
            Matrix inputMatrix = image != null ? null : input.toMatrix(firstLine);
            if (targets == null && needsTargets) {
                throw new ConfigurationException("The sample at line " + firstLine
                        + " has no target values. Put them after a '|'.");
            }
            Matrix targetMatrix = targets == null ? null : targets.toMatrix(firstLine);
            return image != null ? Sample.createSample(image, targetMatrix)
                    : Sample.createSample(inputMatrix, targetMatrix);
        }
    }

    // The input or target values of a sample
    private static class Values
    {
        private final String what;
        private final int rows, columns;
        private final List<Double> values = new ArrayList<>();
        private int numLines = 0;
        private String badLine = null; // describes the first line that isn't a row

        Values(String what, int[] size)
        {
            this.what = what;
            this.rows = size[0];
            this.columns = size[1];
        }

        boolean isEmpty()
        {
            return values.isEmpty();
        }

        boolean isFull()
        {
            return values.size() >= rows * columns;
        }

        void addLine(String line, int lineNum) throws ConfigurationException
        {
            int count = 0;
            for (String value : SEPARATOR.split(line)) {
                if (!value.isEmpty()) {
                    values.add(parseNumber(value, "Line " + lineNum));
                    count++;
                }
            }
            if (count > 0) {
                numLines++;
                if (count != columns && badLine == null) {
                    badLine = "Line " + lineNum + " has " + count + " " + what + " values, but a row of the "
                            + rows + "x" + columns + " layer has " + columns + ".";
                }
            }
        }

        Matrix toMatrix(int firstLine) throws ConfigurationException
        {
            // One value too few in a picture is hard to find, so tell which row it is.
            if (rows > 1 && columns > 1 && numLines > 1 && badLine != null) {
                throw new ConfigurationException(badLine);
            }
            if (values.size() != rows * columns) {
                throw new ConfigurationException("The sample at line " + firstLine + " has " + values.size()
                        + " " + what + " values, but the net needs " + rows * columns
                        + " (" + rows + "x" + columns + ").");
            }
            Matrix m = new Matrix(rows, columns);
            for (int i = 0; i < values.size(); i++) {
                m.set(i / columns, i % columns, values.get(i));
            }
            return m;
        }
    }

    static double parseNumber(String value, String where) throws ConfigurationException
    {
        double result;
        try {
            result = Double.parseDouble(value);
        } catch (NumberFormatException e) {
            result = Double.NaN;
        }
        if (Double.isNaN(result) || Double.isInfinite(result)) {
            throw new ConfigurationException(where + ": '" + value + "' is not a number.");
        }
        return result;
    }

    private ImageData loadImage(String path, int lineNum) throws ConfigurationException
    {
        ImageData img;
        try (InputStream is = URL_PREFIX.matcher(path).matches() ? new URL(path).openStream()
                : new FileInputStream(new File(path).isAbsolute() ? new File(path) : new File(directory, path))) {
            img = readBMP(is, path);
        } catch (IOException ex) {
            throw new ConfigurationException("Line " + lineNum + ": image '" + path
                    + "' could not be loaded. " + ex, ex);
        }
        // Sizes are always rows x columns
        if (img.getNumRows() != inputSize[0] || img.getNumColumns() != inputSize[1]) {
            throw new ConfigurationException("Line " + lineNum + ": image '" + path + "' is "
                    + img.getNumRows() + "x" + img.getNumColumns() + ", but the input layer is "
                    + inputSize[0] + "x" + inputSize[1] + ".");
        }
        return img;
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
}
