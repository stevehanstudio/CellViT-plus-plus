/**
 * Import converted CellViT++ nuclear detections into the current image.
 *
 * Script arguments:
 *   args[0]  path to cellvit_nuclei_polygons.geojson
 *   args[1]  optional path to ROI annotation GeoJSON
 *
 * Import polygons only. Do not also import the centroid file unless you want
 * a second copy of every nucleus.
 */

import qupath.lib.io.PathIO
import qupath.lib.gui.prefs.PathPrefs
import qupath.lib.objects.classes.PathClass

if (args.length < 1) {
    println "Usage: import_cellvit_detections.groovy <polygons.geojson> [rois.geojson]"
    return
}

def polygonFile = new File(args[0])
if (!polygonFile.exists()) {
    println "Polygon GeoJSON not found: " + polygonFile
    return
}

def imageData = getCurrentImageData()
if (imageData == null) {
    println "Open the SVS slide before running this script."
    return
}

def server = imageData.getServer()
println "Image: " + server.getMetadata().getName()
println "Pixel calibration µm: " + server.getPixelCalibration().getAveragedPixelSizeMicrons()
println "Full-resolution size: " + server.getWidth() + " x " + server.getHeight()

// Remove previously imported CellViT detections to avoid duplicates.
def existing = getDetectionObjects().findAll { it.getName()?.startsWith("cellvit-") || it.getPathClass() != null }
if (!existing.isEmpty()) {
    removeObjects(getDetectionObjects(), true)
    println "Cleared existing detections before import."
}

def detections = PathIO.readObjects(polygonFile)
detections.each { obj ->
    if (obj.getName() == null) {
        obj.setName(obj.getID()?.toString())
    }
}
addObjects(detections)
println "Imported detections: " + detections.size()

def classCounts = detections.countBy { it.getPathClass()?.toString() ?: "Unclassified" }
classCounts.each { name, count -> println "  " + name + ": " + count }

if (args.length >= 2) {
    def roiFile = new File(args[1])
    if (roiFile.exists()) {
        def rois = PathIO.readObjects(roiFile)
        addObjects(rois)
        println "Imported ROI annotations: " + rois.size()
    } else {
        println "ROI file not found: " + roiFile
    }
}

// Keep detections visible and classified by color.
setDetectionDisplayMode(DetectionDisplayMode.BOUNDARIES_ONLY)
println "Done. Use the detection overlay toggle and class visibility controls to inspect nuclei."
