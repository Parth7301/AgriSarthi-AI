// AgriSarthi AI — useDiagnosis Hook
import { useCallback } from "react";
import toast from "react-hot-toast";
import { useDiagnosisStore } from "@/store/diagnosisStore";
import { apiClient, filesToBase64, generateRequestId } from "@/utils/api";
import { DiagnoseRequest } from "@/types";

export function useDiagnosis() {
  const store = useDiagnosisStore();

  const submit = useCallback(async () => {
    const { form } = store;

    if (form.images.length === 0) {
      toast.error("Please upload at least one crop image.");
      return;
    }
    if (!form.query.trim()) {
      toast.error("Please describe the problem in your own words.");
      return;
    }

    store.setLoading(true);
    store.setError(null);

    try {
      const imagesB64 = await filesToBase64(form.images);

      const payload: DiagnoseRequest = {
        request_id: generateRequestId(),
        images: imagesB64,
        crop: form.crop || null,
        growth_stage: form.growth_stage || null,
        language: form.language || null,
        location: form.location || null,
        query: form.query,
      };

      const result = await apiClient.diagnose(payload);
      store.setResult(result);

      if (result.status === "success") {
        toast.success("Diagnosis complete!");
      } else if (result.status === "low_confidence") {
        toast("Need clearer images", { icon: "📷" });
      } else if (result.status === "no_kb_match") {
        toast("Crop not in knowledge base", { icon: "⚠️" });
      }
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Request failed";
      store.setError(message);
      toast.error(message);
    } finally {
      store.setLoading(false);
    }
  }, [store]);

  return {
    submit,
    reset: store.reset,
    isLoading: store.isLoading,
    result: store.result,
    error: store.error,
    form: store.form,
    updateForm: store.updateForm,
  };
}
