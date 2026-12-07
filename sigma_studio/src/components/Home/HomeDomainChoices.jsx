import { useState } from 'react';
import { ArrowUpRight, Blocks, MessageSquare, Cpu } from 'lucide-react';
import { useCapabilities } from '../../hooks/useCapabilities';
import { workspaceEntries, navigateStudio } from '../../services/studioNavigation';
import { workDomainFor } from '../../utils/workDomains';
import { roleInitials } from '../common/roleIcons';
import WorkspaceIcon from '../common/WorkspaceIcon';

export default function HomeDomainChoices({ agent, catalog, openTab, onRoleChat }) {
  const { skills, loading, error } = useCapabilities();
  const domain = workDomainFor(agent);
  const tools = workspaceEntries(catalog, skills).filter(entry => workDomainFor(entry).id === domain.id);
  const roles = agent.members?.length ? agent.members : [agent];
  const [active, setActive] = useState('skills');

  return <div className="home-domain-choices" data-agent-component="HomeDomainChoices">
    <header className="home-domain-section-title">
      <div className="home-domain-tabs" role="group" aria-label="Scegli skill o chat dirette">
        <button type="button" aria-pressed={active === 'skills'} onClick={() => setActive('skills')}>
          <Blocks size={13} aria-hidden="true" /> Skill <span>{tools.length}</span>
        </button>
        <button type="button" aria-pressed={active === 'chat'} onClick={() => setActive('chat')}>
          <MessageSquare size={13} aria-hidden="true" /> Chat dirette <span>{roles.length}</span>
        </button>
      </div>
      {active === 'skills' &&
        <button type="button" className="home-domain-browse" onClick={() => navigateStudio({ tabType: 'marketplace', name: 'Skills', section: 'capabilities', domain: domain.id }, openTab)}>
          Esplora <ArrowUpRight size={12} aria-hidden="true" />
        </button>}
    </header>
    {active === 'skills' && <section aria-label={`Skill e strumenti di ${domain.name}`}>
      {error && <p className="home-domain-notice" role="alert">{error}</p>}
      {loading && !tools.length && <p className="home-domain-notice" role="status">Caricamento delle skill…</p>}
      <div className="home-domain-grid">{tools.map(entry => <button key={entry.id} type="button" className="home-domain-choice"
        onClick={() => navigateStudio(entry, openTab)} data-agent-action="open-domain-skill">
        <span className="home-domain-choice-icon"><WorkspaceIcon name={entry.icon} size={17} /></span>
        <span className="home-domain-choice-copy"><strong>{entry.name}</strong><small>{entry.skill && !entry.skill.ready ? 'Da configurare' : entry.skill?.degraded?.length ? 'Disponibilità ridotta' : 'Apri strumento'}</small></span>
        <ArrowUpRight size={13} aria-hidden="true" />
      </button>)}</div>
      {!loading && !tools.length && <p className="home-domain-notice">Nessuno strumento attivo per questo campo. Esplora le skill disponibili o avvia una chat qui sotto.</p>}
    </section>}
    {active === 'chat' && <section aria-label={`Chat dirette di ${domain.name}`}>
      <div className="home-domain-grid">{roles.map(role => <button key={role.id} type="button" className="home-domain-choice is-chat"
        onClick={() => onRoleChat(role.id)} aria-label={`Apri chat con ${role.roleName || role.name}`} data-agent-action="open-role-chat">
        <span className="home-domain-choice-icon is-avatar">{role.image && role.image !== '/images/default.png'
          ? <img src={role.image} alt="" loading="lazy" /> : roleInitials(role.roleName || role.name)}</span>
        <span className="home-domain-choice-copy"><strong>{role.roleName || role.name}</strong>
          <small>{role.baseModel ? <><Cpu size={10} aria-hidden="true" /> Base: {role.baseModel}</> : role.title || 'Avvia una conversazione'}</small></span>
        <MessageSquare size={13} aria-hidden="true" />
      </button>)}</div>
    </section>}
  </div>;
}
