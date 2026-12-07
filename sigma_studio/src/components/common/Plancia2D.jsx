import React from 'react';
import { MonitorSmartphone, Orbit, Presentation, Circle, Users, ArrowUpRight, Layers3 } from 'lucide-react';
import { roleInitials } from './roleIcons';
import { activityText } from './agentActivity';
import { motionFor } from './agentMotion';
import '../../styles/03-modules/plancia-2d.css';

/**
 * Plancia2D — la Home senza WebGL, per l'hardware che la 3D non regge.
 *
 * Gli stessi agenti della plancia 3D, in una griglia leggibile:
 * ritratto, nome, ruolo e quello che l'agente sta facendo, con le stesse
 * modalita' dei personaggi 3D (console, tavolo olografico, presenta, in posa,
 * da un collega), decise dalle stesse regole (agentMotion).
 * Solo DOM e CSS: nessun canvas da ridisegnare continuamente sul Pi.
 */

const MODE_INFO = {
  console: { Icon: MonitorSmartphone, label: 'Alla console' },
  olotavolo: { Icon: Orbit, label: 'Al tavolo olografico' },
  presenta: { Icon: Presentation, label: 'Presenta' },
  posa: { Icon: Circle, label: 'Disponibile' },
  collega: { Icon: Users, label: 'Da un collega' }
};

export default function Plancia2D({ roles = [], selectedAgentId = '', onSelectAgent, activity }) {
  const activeId = activity && activity.state !== 'idle' ? activity.roleId : '';
  const specialistCount = roles.reduce((total, role) => total + (role.members?.length || 1), 0);

  return (
    <section className="plancia2d-scena" aria-labelledby="plancia2d-title"
      data-agent-component="Plancia2D" data-agent-id="home-2d">
      <header className="plancia2d-intro" data-agent-part="intro">
        <div>
          <span className="plancia2d-eyebrow"><Layers3 size={14} aria-hidden="true" /> IL TUO SPAZIO DI LAVORO</span>
          <h1 id="plancia2d-title">Cosa creiamo oggi?</h1>
          <p>Un’idea, il team giusto. Scegli da dove iniziare.</p>
        </div>
        <div className="plancia2d-summary" aria-label={`${roles.length} campi di lavoro, ${specialistCount} specialisti`}>
          <span><strong>{String(roles.length).padStart(2, '0')}</strong> campi di lavoro</span>
          <span><strong>{String(specialistCount).padStart(2, '0')}</strong> specialisti</span>
        </div>
      </header>
      <div className="plancia2d-section-label"><h2>Esplora i campi di lavoro</h2><span>Il tuo team, a un clic</span></div>
      <div className="plancia2d" role="group" aria-label="Campi di lavoro della plancia">

        {roles.map((role, i) => {
          // Il rappresentante mostra anche l'attivita' degli specialisti del suo campo.
          const isActive = role.id === activeId || !!role.members?.some(member => member.id === activeId);
          const mode = isActive ? motionFor(activity) : 'posa';
          const { Icon, label } = MODE_INFO[mode];
          const selected = role.id === selectedAgentId;
          return (
            <button
              key={role.id}
              type="button"
              className={`plancia2d-agent mode-${mode}${isActive ? ' is-active' : ''}${selected ? ' is-selected' : ''}`}
              data-work-domain={role.workDomain || 'general'}
              data-agent-action="select-domain"
              aria-pressed={selected}
              onClick={() => onSelectAgent && onSelectAgent(selected ? null : role)}
              title={`${role.name} — ${role.title || ''}`}
            >
              <span className="plancia2d-card-top"><span className="plancia2d-index">{String(i + 1).padStart(2, '0')}</span><ArrowUpRight size={17} aria-hidden="true" /></span>
              <span className="plancia2d-card-body">
                <span className="plancia2d-avatar">
                  {role.image && role.image !== '/images/default.png'
                    ? <img src={role.image} alt="" loading="lazy" />
                    : roleInitials(role.name)}
                </span>
                <span className="plancia2d-copy">
                  <span className="plancia2d-name">{role.name}</span>
                  <span className="plancia2d-role">{role.title}</span>
                </span>
              </span>
              <span className="plancia2d-card-footer">
                <span className="plancia2d-state">
                  <Icon size={12} aria-hidden="true" />
                  {isActive ? activityText(activity) : label}
                </span>
                <span className="plancia2d-members"><Users size={12} aria-hidden="true" />{role.members?.length || 1} {(role.members?.length || 1) === 1 ? 'specialista' : 'specialisti'}</span>
              </span>
            </button>
          );
        })}
      </div>
      {!roles.length && <p className="plancia2d-empty" role="status">Nessun campo di lavoro disponibile. Gestisci i tuoi specialisti dall’area Agenti.</p>}
    </section>
  );
}
