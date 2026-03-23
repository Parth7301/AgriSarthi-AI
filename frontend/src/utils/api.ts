// AgriSarthi AI — API Client
import axios, { AxiosInstance } from "axios";
import { DiagnoseRequest, DiagnoseResponse } from "@/types";

const BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

class AgriSarthiClient {
  private http: AxiosInstance;

  constructor() {
    this.http = axios.create({
      baseURL: `${BASE_URL}/api/v1`,
      timeout: 60000,
      headers: { "Content-Type": "application/json" },
    });

    this.http.interceptors.response.use(
      (res) => res,
      (err) => {
        const message =
          err.response?.data?.message || err.message || "Unknown error";
        return Promise.reject(new Error(message));
      }
    );
  }

  async diagnose(payload: DiagnoseRequest): Promise<DiagnoseResponse> {
    const { data } = await this.http.post<DiagnoseResponse>(
      "/diagnose",
      payload
    );
    return data;
  }

  async healthCheck() {
    const { data } = await this.http.get("/health");
    return data;
  }
}

export const apiClient = new AgriSarthiClient();

// ─── File to Base64 ───────────────────────────────────────────
export function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = reader.result as string;
      // strip data:image/jpeg;base64, prefix
      resolve(result.split(",")[1] || result);
    };
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

export async function filesToBase64(files: File[]): Promise<string[]> {
  return Promise.all(files.map(fileToBase64));
}

// ─── Request ID generator ─────────────────────────────────────
export function generateRequestId(): string {
  return `${Date.now()}-${Math.random().toString(36).substring(2, 10)}`;
}
