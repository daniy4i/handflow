import AuthenticatedTranslatePage from "@/src/components/AuthenticatedTranslatePage";
import TranslateExperience from "@/src/components/TranslateExperience";

export default function TranslatePage() {
  const hasClerk = Boolean(process.env.NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY);

  if (!hasClerk) {
    return <TranslateExperience />;
  }

  return <AuthenticatedTranslatePage />;
}
