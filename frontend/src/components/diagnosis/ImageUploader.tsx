// AgriSarthi AI — ImageUploader Component
"use client";
import { useCallback } from "react";
import { useDropzone } from "react-dropzone";
import { UploadCloud, X, ImageIcon } from "lucide-react";
import { cn } from "@/utils/cn";

interface Props {
  files: File[];
  onChange: (files: File[]) => void;
  maxFiles?: number;
}

export function ImageUploader({ files, onChange, maxFiles = 5 }: Props) {
  const onDrop = useCallback(
    (accepted: File[]) => {
      const next = [...files, ...accepted].slice(0, maxFiles);
      onChange(next);
    },
    [files, onChange, maxFiles]
  );

  const remove = (index: number) => {
    onChange(files.filter((_, i) => i !== index));
  };

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { "image/*": [".jpg", ".jpeg", ".png", ".webp"] },
    maxFiles: maxFiles - files.length,
    disabled: files.length >= maxFiles,
  });

  return (
    <div className="space-y-3">
      <div
        {...getRootProps()}
        className={cn(
          "border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-colors",
          isDragActive
            ? "border-green-500 bg-green-50"
            : "border-gray-300 hover:border-green-400 hover:bg-green-50/40",
          files.length >= maxFiles && "opacity-50 cursor-not-allowed"
        )}
      >
        <input {...getInputProps()} />
        <UploadCloud className="mx-auto mb-3 text-green-500" size={36} />
        <p className="text-sm font-medium text-gray-700">
          {isDragActive ? "Drop images here..." : "Upload crop images"}
        </p>
        <p className="text-xs text-gray-500 mt-1">
          JPG, PNG, WEBP · Max {maxFiles} images · 5MB each
        </p>
      </div>

      {files.length > 0 && (
        <div className="grid grid-cols-3 gap-2">
          {files.map((file, i) => (
            <div key={i} className="relative group rounded-lg overflow-hidden border border-gray-200">
              <img
                src={URL.createObjectURL(file)}
                alt={`Upload ${i + 1}`}
                className="w-full h-24 object-cover"
              />
              <button
                onClick={() => remove(i)}
                className="absolute top-1 right-1 bg-red-500 text-white rounded-full p-0.5 opacity-0 group-hover:opacity-100 transition-opacity"
              >
                <X size={12} />
              </button>
              <div className="absolute bottom-0 left-0 right-0 bg-black/40 px-1 py-0.5">
                <p className="text-white text-xs truncate flex items-center gap-1">
                  <ImageIcon size={10} />
                  {file.name}
                </p>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
