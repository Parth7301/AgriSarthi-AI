// AgriSarthi AI — Main Page
"use client";
import { Toaster } from "react-hot-toast";
import { DiagnosisForm } from "@/components/diagnosis/DiagnosisForm";
import { DiagnosisResult } from "@/components/diagnosis/DiagnosisResult";
import { useDiagnosisStore } from "@/store/diagnosisStore";
import { Leaf } from "lucide-react";

export default function HomePage() {
  const { result, isLoading } = useDiagnosisStore();

  return (
    <div className="min-h-screen bg-gradient-to-b from-green-50 to-white">
      <Toaster position="top-center" />

      {/* Header */}
      <header className="bg-white border-b border-gray-100 sticky top-0 z-10">
        <div className="max-w-lg mx-auto px-4 py-3 flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-lg bg-green-600 flex items-center justify-center">
            <Leaf className="text-white" size={16} />
          </div>
          <div>
            <h1 className="font-bold text-gray-900 text-sm leading-none">AgriSarthi AI</h1>
            <p className="text-xs text-gray-500">Smart Crop Doctor</p>
          </div>
          <div className="ml-auto flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-green-500" />
            <span className="text-xs text-gray-500">Online</span>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-lg mx-auto px-4 py-6">
        {!result ? (
          <DiagnosisForm />
        ) : (
          <DiagnosisResult result={result} />
        )}
      </main>
    </div>
  );
}
