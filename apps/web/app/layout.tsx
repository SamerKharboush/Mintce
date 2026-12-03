import "./globals.css";

export const metadata = {
  title: "Molecular Intelligence | Discovery Workspace",
  description: "Evidence-first molecular discovery readiness dashboard.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
