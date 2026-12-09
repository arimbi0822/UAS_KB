package zoya.arimbi.uaskb.data.model

/**
 * Supported corn kernel quality classes for YOLOv8n detection.
 */
enum class CornClass(
    val classId: Int,
    val label: String,
    val colorHex: Long
) {
    GOOD(classId = 0, label = "Good", colorHex = 0xFF2E7D32L),
    DEFECT(classId = 1, label = "Defect", colorHex = 0xFFC62828L);

    companion object {
        fun fromClassId(id: Int): CornClass? = entries.firstOrNull { it.classId == id }
    }
}
