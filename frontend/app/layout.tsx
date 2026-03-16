import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "TerraWatch — Satellite Environmental Intelligence",
  description: "AI-powered satellite change detection and future prediction for environmental monitoring",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}