package neural2d.config;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileNotFoundException;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import javax.xml.parsers.DocumentBuilder;
import javax.xml.parsers.DocumentBuilderFactory;
import javax.xml.parsers.ParserConfigurationException;
import org.w3c.dom.DOMConfiguration;
import org.w3c.dom.DOMException;
import org.w3c.dom.Document;
import org.w3c.dom.NamedNodeMap;
import org.w3c.dom.Node;
import org.w3c.dom.NodeList;
import org.w3c.dom.bootstrap.DOMImplementationRegistry;
import org.w3c.dom.ls.DOMImplementationLS;
import org.w3c.dom.ls.LSSerializer;
import org.xml.sax.InputSource;
import org.xml.sax.SAXException;

/**
 * <p>
 * <p>
 * <p>
 * Copyright (c) 2015 Michael C. Whidden
 * @author Michael C. Whidden
 */
public class XMLConfig {

    public static void writeDocument(Document dom, File file)
            throws ConfigurationException
    {
        String fileName = file.getPath();
        try {
            writeDocument(dom, new FileOutputStream(file));
        } catch (FileNotFoundException ex) {
            throw new ConfigurationException("Exception while writing configuration file '" + fileName + "'.", ex);
        }
    }

    public static void writeDocument(Document dom, String fileName)
            throws ConfigurationException
    {
        try {
            writeDocument(dom, new FileOutputStream(fileName));
        } catch (FileNotFoundException ex) {
            throw new ConfigurationException("Exception while writing configuration file '" + fileName + "'.", ex);
        }
    }

    public static void writeDocument(Document dom, OutputStream os)
            throws ConfigurationException
    {
        try {
            DOMImplementationRegistry registry = DOMImplementationRegistry.newInstance();

            DOMImplementationLS impl =
                    (DOMImplementationLS)registry.getDOMImplementation("LS");

            LSSerializer writer = impl.createLSSerializer();
            writer.setNewLine("\n");
            DOMConfiguration domConfiguration = writer.getDomConfig();
            if (domConfiguration.canSetParameter("format-pretty-print", Boolean.TRUE)) {
                writer.getDomConfig().setParameter("format-pretty-print", Boolean.TRUE);
            }
            //LSOutput out = impl.createLSOutput();
            //out.setEncoding("UTF-8");
            String docStr = writer.writeToString(dom.getDocumentElement());
            docStr = docStr.replaceFirst("^<[^>]*>", "");
            os.write(docStr.getBytes());
        } catch (InstantiationException | IllegalAccessException | ClassNotFoundException | IOException ex) {
            throw new ConfigurationException("Exception while writing configuration file.", ex);
        }
    }

    public static Document createDocument(String rootNode) throws ConfigurationException
    {
        Document doc;
        try {
            doc = DocumentBuilderFactory.newInstance().newDocumentBuilder().newDocument();
        } catch (ParserConfigurationException ex) {
            throw new ConfigurationException("XML internal error", ex);
        }
        Node root = doc.createElement(rootNode);
        doc.appendChild(root);
        return doc;
    }

    protected static Document getDocument(String configFilename,
            String dtd) throws ConfigurationException
    {
        try {
            return getDocument(new File(configFilename), dtd);
        } catch (ConfigurationException e){
            throw new ConfigurationException("Error parsing file '" + configFilename + "'", e);
        }
    }

    protected static Document getDocument(File f,
            String dtd) throws ConfigurationException
    {
        String configFilename = f.getPath();
        if(!f.isFile()){
            throw new ConfigurationException("Input file '"
                    + configFilename + "' not found.");
        }

        FileInputStream fis;

        try {
            fis = new FileInputStream(f);
        } catch (IOException e){
            throw new ConfigurationException("Error opening file '" + configFilename + "'", e);
        }
        try {
            return getDocument(fis, dtd);
        } catch (ConfigurationException e){
            throw new ConfigurationException("Error parsing file '" + configFilename + "'", e);
        }
    }

    protected static Document getDocument(InputStream fis, String dtd) throws ConfigurationException
    {
        try {
            DocumentBuilderFactory factory = DocumentBuilderFactory.newInstance();
            factory.setValidating(true);
            DocumentBuilder parser = factory.newDocumentBuilder();
            SAXErrorHandler eh = new SAXErrorHandler();
            parser.setErrorHandler(eh);
            Document document = parser.parse(new InputSource(prependDTD(fis, dtd)));
            if(eh.exception != null){
                throw new ConfigurationException("Parse error.", eh.exception);
            }
            if(eh.warning != null){
                System.err.println(eh.warning);
            }
            return document;
        } catch (ParserConfigurationException | SAXException | IOException ex) {
            throw new ConfigurationException("Parse error.", ex);
        }
    }

    // Matches an XML declaration, e.g. <?xml version="1.0"?>
    private static final Pattern XML_DECLARATION =
            Pattern.compile("^\\s*(<\\?xml\\s.*?\\?>)", Pattern.DOTALL);

    /**
     * Put our DTD in front of the user's document. An XML declaration may
     * only appear at the very start, so if the user's document has one, it
     * replaces the one in the DTD.
     */
    private static InputStream prependDTD(InputStream is, String dtd) throws IOException
    {
        ByteArrayOutputStream buff = new ByteArrayOutputStream();
        byte[] chunk = new byte[8192];
        int len;
        while((len = is.read(chunk)) >= 0){
            buff.write(chunk, 0, len);
        }
        // ISO-8859-1 maps bytes to chars one-to-one, so the user's bytes
        // survive the round trip whatever their real encoding is.
        String doc = new String(buff.toByteArray(), StandardCharsets.ISO_8859_1);
        Matcher m = XML_DECLARATION.matcher(doc);
        if(m.find()){
            dtd = m.group(1) + XML_DECLARATION.matcher(dtd).replaceFirst("");
            doc = doc.substring(m.end());
        }
        return new ByteArrayInputStream((dtd + doc).getBytes(StandardCharsets.ISO_8859_1));
    }

    protected static String getNodeContent(Node childNode) throws DOMException
    {
        return childNode.getChildNodes().item(0).getNodeValue();
    }

    protected static Iterable<Node> getChildElements(Node elem)
    {
        NodeList nl = elem.getChildNodes();
        List<Node> l = new ArrayList<>(nl.getLength());
        for (int i = 0; i < nl.getLength(); i++) {
            if(nl.item(i).getNodeType() == Node.ELEMENT_NODE){
                l.add(nl.item(i));
            }
        }
        return l;
    }

    protected static String getAttribute(Node node, String att)
    {
        NamedNodeMap attributes = node.getAttributes();
        if (attributes == null) {
            return null;
        }
        Node nameNode = attributes.getNamedItem(att);
        if (nameNode == null) {
            return null;
        }
        return nameNode.getNodeValue();
    }

    protected static String getNameAttribute(Node node)
    {
        return getAttribute(node, "name");
    }

    protected static int[] extractTwoNums(String tempString)
            throws NumberFormatException
    {
        int ary[] = new int[2];
        int idx = tempString.indexOf("x");
        if(idx < 0){
            ary[0] = Integer.parseInt(tempString);
            ary[1] = 1;
        } else {
            ary[0] = Integer.parseInt(tempString.substring(0,idx));
            ary[1] = Integer.parseInt(tempString.substring(idx+1));
        }
        return ary;
    }


    public XMLConfig()
    {
    }

}
