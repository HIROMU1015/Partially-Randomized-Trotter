"""H-chain progress projection, leaving exact results and final exports intact."""


def wave_progress(results, *, previous_methods=None):
    """Summarize an open PBS wave whose evaluations can be replayed from the queue."""
    open_reasons = ('WORK_SLICE_YIELDED', 'UNRESOLVED_SCALED_SCOPE')
    # Once an earlier hold or stop has changed, publish the new complete
    # report before deferring further waves. Resume still reads its methods.
    if any(row.get('execution_holds') or row.get('stop_reason') not in open_reasons
           for row in (previous_methods or {}).values()):
        return None
    methods = {}
    for name, result in results.items():
        reason = result.get('stop_reason')
        groups = result.get('by_configuration')
        if (reason not in open_reasons
                or result.get('execution_holds') or result.get('prior_q3_holds')
                or result.get('scaled_shots', {}).get('technical_recovery')
                or not isinstance(groups, list)
                or any(allocation.get('status') in ('TECHNICAL_HOLD', 'UNKNOWN')
                       for group in groups for allocation in group.get('allocations', ()))):
            return None
        best = result.get('best') or {}
        methods[name] = dict(stop_reason=reason, new_calls=result.get('new_calls', 0),
                             evaluated_count=result.get('evaluated_count'),
                             configurations=len(groups), best_configuration_id=best.get('configuration_id'),
                             best_cost=best.get('cost_display'))
    return methods


def intermediate_report(document):
    """Omit repeated evaluation arrays only while the optimizer is running.

    The durable original job outcomes and the selector's full in-memory
    results are unchanged. The normal final report retains the old schema
    and exports exact resume records.
    """
    projected=dict(document,report_phase='INTERMEDIATE',
                   resume_records_exported=False,
                   exact_result_source='jobs/<method>/<job_id>/OUTCOME.json')
    methods={}
    for method,result in document.get('methods',{}).items():
        row=dict(result)
        counts={}
        for name in ('evaluated','resume_records'):
            if isinstance(row.get(name),list):
                counts[name]=len(row.pop(name))
        if counts:
            row['intermediate_evaluation_counts']=counts
        methods[method]=row
    projected['methods']=methods
    return projected
