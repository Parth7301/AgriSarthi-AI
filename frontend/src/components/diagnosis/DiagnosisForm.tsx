// AgriSarthi AI — DiagnosisForm Component
"use client";
import { ImageUploader } from "./ImageUploader";
import { useDiagnosis } from "@/hooks/useDiagnosis";
import { Language } from "@/types";
import { Loader2, Leaf, Sprout } from "lucide-react";

const LANGUAGE_OPTIONS: { value: Language; label: string }[] = [
  { value: "hindi", label: "हिंदी" },
  { value: "marathi", label: "मराठी" },
  { value: "english", label: "English" },
];

const STAGE_OPTIONS = [
  { value: "", label: "Auto detect" },
  { value: "seedling", label: "Seedling (अंकुर)" },
  { value: "vegetative", label: "Vegetative (वनस्पति)" },
  { value: "flowering", label: "Flowering (फूल)" },
  { value: "fruiting", label: "Fruiting (फल)" },
  { value: "maturity", label: "Maturity (पकना)" },
];

export function DiagnosisForm() {
  const { submit, isLoading, form, updateForm } = useDiagnosis();

  return (
    <div className="bg-white rounded-2xl shadow-sm border border-gray-100 p-6 space-y-5">
      {/* Header */}
      <div className="flex items-center gap-2">
        <div className="w-9 h-9 rounded-xl bg-green-100 flex items-center justify-center">
          <Leaf className="text-green-600" size={18} />
        </div>
        <div>
          <h2 className="font-semibold text-gray-900 text-sm">Crop Diagnosis</h2>
          <p className="text-xs text-gray-500">Upload images & describe the problem</p>
        </div>
      </div>

      {/* Image Upload */}
      <ImageUploader
        files={form.images}
        onChange={(files) => updateForm({ images: files })}
        maxFiles={5}
      />

      {/* Language */}
      <div>
        <label className="block text-xs font-medium text-gray-700 mb-1.5">Language / भाषा</label>
        <div className="flex gap-2">
          {LANGUAGE_OPTIONS.map((opt) => (
            <button
              key={opt.value}
              onClick={() => updateForm({ language: opt.value })}
              className={`flex-1 py-2 px-3 rounded-lg text-sm font-medium border transition-colors ${
                form.language === opt.value
                  ? "bg-green-600 text-white border-green-600"
                  : "bg-white text-gray-700 border-gray-200 hover:border-green-400"
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Crop + Stage row */}
      <div className="grid grid-cols-2 gap-3">
        <div>
          <label className="block text-xs font-medium text-gray-700 mb-1.5">
            Crop (optional)
          </label>
          <input
            type="text"
            placeholder="e.g. Cotton, Wheat"
            value={form.crop}
            onChange={(e) => updateForm({ crop: e.target.value })}
            className="w-full rounded-lg border border-gray-200 px-3 py-2 text-sm text-gray-900 placeholder-gray-400 focus:outline-none focus:ring-2 focus:ring-green-400 focus:border-transparent"
          />
        </div>
        <div>
          <label className="block text-xs font-medium text-gray-700 mb-1.5">
            Growth Stage
          </label>
          <select
            value={form.growth_stage}
            onChange={(e) => updateForm({ growth_stage: e.target.value })}
            className="w-full rounded-lg border border-gray-200 px-3 py-2 text-sm text-gray-700 focus:outline-none focus:ring-2 focus:ring-green-400 focus:border-transparent"
          >
            {STAGE_OPTIONS.map((o) => (
              <option key={o.value} value={o.value}>{o.label}</option>
            ))}
          </select>
        </div>
      </div>

      {/* Location */}
      <div>
        <label className="block text-xs font-medium text-gray-700 mb-1.5">
          Location (optional)
        </label>
        <input
          type="text"
          placeholder="e.g. Yavatmal, Maharashtra"
          value={form.location}
          onChange={(e) => updateForm({ location: e.target.value })}
          className="w-full rounded-lg border border-gray-200 px-3 py-2 text-sm text-gray-900 placeholder-gray-400 focus:outline-none focus:ring-2 focus:ring-green-400 focus:border-transparent"
        />
      </div>

      {/* Query */}
      <div>
        <label className="block text-xs font-medium text-gray-700 mb-1.5">
          Describe the problem / समस्या बताएं
        </label>
        <textarea
          rows={3}
          placeholder="e.g. माझ्या कापसाला किड लागली आहे / My cotton leaves are curling..."
          value={form.query}
          onChange={(e) => updateForm({ query: e.target.value })}
          className="w-full rounded-lg border border-gray-200 px-3 py-2 text-sm text-gray-900 placeholder-gray-400 focus:outline-none focus:ring-2 focus:ring-green-400 focus:border-transparent resize-none"
        />
      </div>

      {/* Submit */}
      <button
        onClick={submit}
        disabled={isLoading || form.images.length === 0 || !form.query.trim()}
        className="w-full py-3 px-4 rounded-xl bg-green-600 text-white font-semibold text-sm flex items-center justify-center gap-2 hover:bg-green-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
      >
        {isLoading ? (
          <>
            <Loader2 size={16} className="animate-spin" />
            Analyzing...
          </>
        ) : (
          <>
            <Sprout size={16} />
            Diagnose Crop
          </>
        )}
      </button>
    </div>
  );
}
