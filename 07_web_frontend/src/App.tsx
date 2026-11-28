import { useState } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { LandingView } from './views/LandingView';
import { InferenceView } from './views/InferenceView';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      refetchOnWindowFocus: false,
      retry: 2,
    },
  },
});

function App() {
  const [activeTab, setActiveTab] = useState<'landing' | 'inference'>('landing');
  const [landingSection, setLandingSection] = useState<string>();

  // Each view opens at its own top, not at the scroll position the last one was left on.
  const openLanding = (section?: string) => {
    setLandingSection(section);
    setActiveTab('landing');
    window.scrollTo({ top: 0, behavior: 'instant' });
  };

  const openInference = () => {
    setActiveTab('inference');
    window.scrollTo({ top: 0, behavior: 'instant' });
  };

  return (
    <QueryClientProvider client={queryClient}>
      {activeTab === 'landing' ? (
        <LandingView onNavigateToInference={openInference} initialSection={landingSection} />
      ) : (
        <InferenceView onNavigateToLanding={openLanding} />
      )}
    </QueryClientProvider>
  );
}

export default App;
