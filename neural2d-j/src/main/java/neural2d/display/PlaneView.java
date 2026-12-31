package neural2d.display;

import java.util.ArrayList;
import java.util.List;
import jgl.GL;
import jgl.GLAUX;
import jgl.GLUT;

/**
 * @author Michael C. Whidden
 */
class PlaneView extends View
{

    final List<LayerView> layers = new ArrayList<>();

    public PlaneView(NetView netView, GL myGL, GLAUX myAUX, GLUT myUT)
    {
        super(netView, myGL, myAUX, myUT);
    }

    public void addLayer(LayerView layer)
    {
        this.layers.add(layer);
    }

    public int size()
    {
        return layers.size();
    }

    @Override
    public void render()
    {

    }

    /**
     * Arrange the layers within the plane, repositioning them appropriately.
     */
    @Override
    void layout()
    {
        // Divide the plane into a grid that has a cell for each layer. A single
        // layer occupies the whole plane, and two are above each other.
        int numRows = (int) Math.ceil(Math.sqrt(size()));
        int numColumns = (size() + numRows - 1) / numRows;
        float height = size[1] / numRows;
        float depth = size[2] / numColumns;
        for (int i = 0; i < size(); i++) {
            LayerView layer = layers.get(i);
            layer.resize(size[0], height, depth);
            layer.reposition(pos[0],
                    pos[1] + (i / numColumns) * height,
                    pos[2] + (i % numColumns) * depth);
        }
        for (LayerView layer : layers) {
            layer.layout();
        }
    }
}
