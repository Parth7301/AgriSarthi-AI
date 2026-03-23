// AgriSarthi AI — DiagnosisResult Component
"use client";
import { DiagnoseResponse, Severity } from "@/types";
import {
  AlertTriangle, CheckCircle2, Info, XCircle,
  Calendar, ShieldAlert, Sprout, TrendingDown, RotateCcw
} from "lucide-react";
import { useDiagnosisStore } from "@/store/diagnosisStore";
import { cn } from "@/utils/cn";

const SEVERITY_CONFIG: Record<Severity, { color: string; icon: React.ReactNode; label: string }> = {
  LOW: { color: "green", icon: <CheckCircle2 size={16} />, label: "Low" },
  MEDIUM: { color: "amber", icon: <Info size={16} />, label: "Medium" },
  HIGH: { color: "orange", icon: <AlertTriangle size={16} />, label: "High" },
  CRITICAL: { color: "red", icon: <XCircle size={16} />, label: "Critical" },
};

const SEVERITY_CLASSES: Record<Severity, string> = {
  LOW: "bg-green-50 text-green-800 border-green-200",
  MEDIUM: "bg-amber-50 text-amber-800 border-amber-200",
  HIGH: "bg-orange-50 text-orange-800 border-orange-200",
  CRITICAL: "bg-red-50 text-red-800 border-red-200",
};

interface Props {
  result: DiagnoseResponse;
}

export function DiagnosisResult({ result }: Props) {
  const reset = useDiagnosisStore((s) => s.reset);

  if (result.status !== "success" || !result.advisory) {
    return (
      <div className="bg-amber-50 border border-amber-200 rounded-2xl p-6 space-y-3">
        <div className="flex items-center gap-2 text-amber-700 font-semibold">
          <AlertTriangle size={18} />
          Action Required
        </div>
        <p className="text-sm text-amber-800">{result.action_required}</p>
        <button
          onClick={reset}
          className="text-sm text-amber-700 underline flex items-center gap-1"
        >
          <RotateCcw size={14} /> Try again
        </button>
      </div>
    );
  }

  const { advisory } = result;
  const sev = SEVERITY_CONFIG[advisory.severity];
  const confidence = Math.round(advisory.identification_confidence * 100);

  return (
    <div className="space-y-4">
      {/* Disease Header */}
      <div className="bg-white rounded-2xl border border-gray-100 shadow-sm p-5">
        <div className="flex items-start justify-between gap-3">
          <div>
            <p className="text-xs text-gray-500 uppercase tracking-wide font-medium mb-1">
              Detected Disease
            </p>
            <h2 className="text-xl font-bold text-gray-900">{advisory.disease_name}</h2>
            <p className="text-sm text-gray-500 mt-0.5">{advisory.crop} · {advisory.growth_stage}</p>
          </div>
          <span className={cn("flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-semibold border", SEVERITY_CLASSES[advisory.severity])}>
            {sev.icon}
            {sev.label} Severity
          </span>
        </div>

        {/* Confidence bar */}
        <div className="mt-4">
          <div className="flex justify-between text-xs text-gray-500 mb-1">
            <span>Identification confidence</span>
            <span className="font-medium text-gray-700">{confidence}%</span>
          </div>
          <div className="h-2 bg-gray-100 rounded-full overflow-hidden">
            <div
              className="h-full bg-green-500 rounded-full transition-all"
              style={{ width: `${confidence}%` }}
            />
          </div>
        </div>

        <p className="text-xs text-gray-500 mt-2">{advisory.severity_reason}</p>
      </div>

      {/* Advisory Text */}
      <div className="bg-green-50 border border-green-200 rounded-2xl p-5">
        <p className="text-xs font-semibold text-green-700 uppercase tracking-wide mb-2">
          Advisory / सलाह
        </p>
        <p className="text-sm text-green-900 leading-relaxed whitespace-pre-wrap">
          {advisory.advisory_text}
        </p>
        {advisory.kvk_referral && (
          <p className="mt-3 text-sm font-semibold text-red-700">{advisory.kvk_referral}</p>
        )}
      </div>

      {/* Treatment */}
      {advisory.treatment.products.length > 0 && (
        <div className="bg-white rounded-2xl border border-gray-100 shadow-sm p-5 space-y-4">
          <p className="text-sm font-semibold text-gray-900 flex items-center gap-2">
            <Sprout size={16} className="text-green-600" />
            Recommended Treatment
          </p>
          <p className="text-sm text-gray-700 bg-gray-50 rounded-lg p-3">
            <span className="font-medium">Immediate action: </span>
            {advisory.treatment.immediate_action}
          </p>
          <div className="space-y-3">
            {advisory.treatment.products.map((p, i) => (
              <div key={i} className="border border-gray-100 rounded-xl p-4 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-sm text-gray-900">{p.product_name}</span>
                  <span className="text-xs bg-green-100 text-green-700 px-2 py-0.5 rounded-full">
                    {p.dose_per_acre}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-1 text-xs text-gray-600">
                  <span><span className="text-gray-400">Ingredient:</span> {p.active_ingredient}</span>
                  <span><span className="text-gray-400">Water:</span> {p.water_volume}</span>
                  <span><span className="text-gray-400">Timing:</span> {p.timing}</span>
                  <span><span className="text-gray-400">Method:</span> {p.application_method}</span>
                </div>
                <div className="bg-red-50 rounded-lg px-3 py-2 flex items-center gap-2">
                  <ShieldAlert size={13} className="text-red-500 shrink-0" />
                  <span className="text-xs text-red-700 font-medium">
                    Safety: {p.safety_waiting_period}
                  </span>
                </div>
              </div>
            ))}
          </div>
          <p className="text-xs text-gray-500 italic">{advisory.treatment.spray_reminder}</p>
        </div>
      )}

      {/* Spray Calendar */}
      {advisory.treatment.spray_calendar.length > 0 && (
        <div className="bg-white rounded-2xl border border-gray-100 shadow-sm p-5">
          <p className="text-sm font-semibold text-gray-900 flex items-center gap-2 mb-3">
            <Calendar size={16} className="text-blue-500" />
            Spray Calendar
          </p>
          <div className="space-y-2">
            {advisory.treatment.spray_calendar.map((entry, i) => (
              <div key={i} className="flex items-center gap-3 text-sm">
                <span className="w-12 text-center bg-blue-50 text-blue-700 font-bold rounded-lg py-1 text-xs shrink-0">
                  Day {entry.day}
                </span>
                <div className="min-w-0">
                  <span className="font-medium text-gray-800">{entry.product}</span>
                  <span className="text-gray-400 mx-1">·</span>
                  <span className="text-gray-600">{entry.dose}</span>
                  <p className="text-xs text-gray-400 truncate">{entry.purpose}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Yield Impact */}
      <div className="bg-white rounded-2xl border border-gray-100 shadow-sm p-5">
        <p className="text-sm font-semibold text-gray-900 flex items-center gap-2 mb-3">
          <TrendingDown size={16} className="text-orange-500" />
          Yield Impact
        </p>
        <div className="grid grid-cols-2 gap-3">
          <div className="bg-red-50 rounded-xl p-3">
            <p className="text-xs text-red-500 font-medium mb-1">If untreated</p>
            <p className="text-sm text-red-800 font-semibold">{advisory.yield_impact.if_untreated}</p>
          </div>
          <div className="bg-green-50 rounded-xl p-3">
            <p className="text-xs text-green-600 font-medium mb-1">If treated</p>
            <p className="text-sm text-green-800 font-semibold">{advisory.yield_impact.if_treated}</p>
          </div>
        </div>
      </div>

      {/* Safety Warnings */}
      {advisory.safety_warnings.length > 0 && (
        <div className="bg-amber-50 border border-amber-200 rounded-2xl p-4">
          <p className="text-xs font-semibold text-amber-700 mb-2 flex items-center gap-1.5">
            <ShieldAlert size={14} /> Safety Precautions
          </p>
          <ul className="space-y-1">
            {advisory.safety_warnings.map((w, i) => (
              <li key={i} className="text-xs text-amber-800 flex items-start gap-1.5">
                <span className="mt-1 w-1.5 h-1.5 rounded-full bg-amber-400 shrink-0" />
                {w}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Reset */}
      <button
        onClick={reset}
        className="w-full py-2.5 rounded-xl border border-gray-200 text-sm text-gray-600 hover:bg-gray-50 flex items-center justify-center gap-2 transition-colors"
      >
        <RotateCcw size={14} /> New Diagnosis
      </button>
    </div>
  );
}
