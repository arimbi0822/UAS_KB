package zoya.arimbi.uaskb.ui

import android.view.LayoutInflater
import android.view.ViewGroup
import androidx.core.content.ContextCompat
import androidx.recyclerview.widget.DiffUtil
import androidx.recyclerview.widget.ListAdapter
import androidx.recyclerview.widget.RecyclerView
import zoya.arimbi.uaskb.R
import zoya.arimbi.uaskb.data.model.PourRecord
import zoya.arimbi.uaskb.databinding.ItemPourRecordBinding
import java.util.Locale

/**
 * Displays per-pour quality records inside the Multi-Pour Batch Session card.
 */
class PourHistoryAdapter :
    ListAdapter<PourRecord, PourHistoryAdapter.PourViewHolder>(PourDiffCallback) {

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): PourViewHolder {
        val binding = ItemPourRecordBinding.inflate(
            LayoutInflater.from(parent.context),
            parent,
            false
        )
        return PourViewHolder(binding)
    }

    override fun onBindViewHolder(holder: PourViewHolder, position: Int) {
        holder.bind(getItem(position))
    }

    class PourViewHolder(
        private val binding: ItemPourRecordBinding
    ) : RecyclerView.ViewHolder(binding.root) {

        fun bind(record: PourRecord) {
            val ctx = binding.root.context
            binding.tvPourTitle.text = ctx.getString(R.string.pour_item_title, record.pourId)
            binding.tvPourCounts.text = ctx.getString(
                R.string.pour_item_counts,
                record.goodCount,
                record.defectCount,
                record.totalCount
            )
            binding.tvPourPercent.text = String.format(Locale.US, "%.1f%%", record.goodPercentage)

            val badgeTextRes = if (record.isFeasible) {
                R.string.status_feasible
            } else {
                R.string.status_not_feasible
            }
            val badgeColorRes = if (record.isFeasible) R.color.corn_good else R.color.corn_defect
            val badgeBgRes = if (record.isFeasible) R.color.corn_good_bg else R.color.corn_defect_bg

            binding.tvPourBadge.text = ctx.getString(badgeTextRes)
            binding.tvPourBadge.setTextColor(ContextCompat.getColor(ctx, badgeColorRes))
            binding.tvPourBadge.setBackgroundColor(ContextCompat.getColor(ctx, badgeBgRes))

            binding.tvPourMetrics.text = if (record.metrics.usedTiling) {
                ctx.getString(
                    R.string.metrics_format_tiled,
                    record.metrics.totalMs,
                    record.metrics.tileCount
                )
            } else {
                ctx.getString(
                    R.string.metrics_format,
                    record.metrics.totalMs,
                    record.metrics.tileCount
                )
            }
        }
    }

    private object PourDiffCallback : DiffUtil.ItemCallback<PourRecord>() {
        override fun areItemsTheSame(oldItem: PourRecord, newItem: PourRecord): Boolean =
            oldItem.pourId == newItem.pourId && oldItem.timestampMs == newItem.timestampMs

        override fun areContentsTheSame(oldItem: PourRecord, newItem: PourRecord): Boolean =
            oldItem == newItem
    }
}
