// AgriSarthi AI — Global State (Zustand)
import { create } from "zustand";
import { DiagnoseResponse, DiagnosisFormState, Language } from "@/types";

interface DiagnosisStore {
  isLoading: boolean;
  result: DiagnoseResponse | null;
  error: string | null;
  form: DiagnosisFormState;

  setLoading: (v: boolean) => void;
  setResult: (r: DiagnoseResponse | null) => void;
  setError: (e: string | null) => void;
  updateForm: (partial: Partial<DiagnosisFormState>) => void;
  reset: () => void;
}

const defaultForm: DiagnosisFormState = {
  images: [],
  crop: "",
  growth_stage: "",
  language: "hindi" as Language,
  location: "",
  query: "",
};

export const useDiagnosisStore = create<DiagnosisStore>((set) => ({
  isLoading: false,
  result: null,
  error: null,
  form: defaultForm,

  setLoading: (v) => set({ isLoading: v }),
  setResult: (r) => set({ result: r, error: null }),
  setError: (e) => set({ error: e, isLoading: false }),
  updateForm: (partial) =>
    set((s) => ({ form: { ...s.form, ...partial } })),
  reset: () =>
    set({ isLoading: false, result: null, error: null, form: defaultForm }),
}));
