/**
 * Show one predicted class, or restore all classes.
 *
 * Script arguments:
 *   args[0]  class name, or ALL
 *
 * Examples:
 *   Connective
 *   Inflammatory
 *   Neoplastic
 *   ALL
 */

if (args.length < 1) {
    println "Usage: set_class_visibility.groovy <Connective|Inflammatory|Neoplastic|ALL>"
    return
}

def requested = args[0]
def detections = getDetectionObjects()
if (requested.equalsIgnoreCase("ALL")) {
    detections.each { it.setHidden(false) }
    println "Showing all detections: " + detections.size()
    return
}

int shown = 0
detections.each { obj ->
    def name = obj.getPathClass()?.getName()
    def hide = name == null || !name.equalsIgnoreCase(requested)
    obj.setHidden(hide)
    if (!hide) {
        shown++
    }
}
println "Showing class " + requested + ": " + shown + " detections"
