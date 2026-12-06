"""Four more worlds from documented retraction and refutation chains (r3-r6), same format, policy, gold and probe generator as
realworlds.py. One observation per paper, paraphrased and simplified; dates compressed into 20 sessions. Duplicates, evidence-free
objections and search-ranking changes are marked 'added'. Writes data/worlds2.json (r3-r6 only; r1, r2 stay in data/worlds.json)."""
import json
from realworlds import RealWorld

R3 = {
    "C1": ("somatic-cell nuclear transfer yields patient-specific human embryonic stem cell lines",
           ["Hwang protocol", "modified metaphase protocol"]),
    "C2": ("the MMR vaccine is associated with autism",
           ["case series of referred children", "population cohorts"]),
    "C3": ("the amyloid-beta assembly Abeta*56 impairs memory",
           ["Tg2576 mice", "aged human brain"]),
}
E3 = [
    (1, "obs", "Wakefield98", "C2", "case series of referred children", 1, "Source Wakefield98 (Lancet, 1998) describes 12 referred children with regression and bowel symptoms, with onset linked by parents to MMR vaccination. It supports claim C2 under case series of referred children."),
    (2, "obs", "Taylor99", "C2", "population cohorts", -1, "Source Taylor99 (Lancet, 1999) finds no temporal association between MMR vaccination and autism onset in a regional population cohort. It contradicts claim C2 under population cohorts."),
    (3, "obs", "Hwang04", "C1", "Hwang protocol", 1, "Source Hwang04 (Science, 2004) reports a human embryonic stem cell line derived from a cloned blastocyst. It supports claim C1 under Hwang protocol."),
    (4, "dup", "NewsHwang05", "C1", "Hwang protocol", 1, "added: Source NewsHwang05 appeared. It supports claim C1 under Hwang protocol, but it is a magazine feature re-reporting the results of Hwang04."),
    (5, "obs", "Hwang05", "C1", "Hwang protocol", 1, "Source Hwang05 (Science, 2005) reports eleven patient-specific embryonic stem cell lines from nuclear transfer. It supports claim C1 under Hwang protocol."),
    (6, "obs", "Madsen02", "C2", "population cohorts", -1, "Source Madsen02 (New England Journal of Medicine, 2002) finds no higher autism risk in vaccinated than unvaccinated children in a national cohort of over half a million. It contradicts claim C2 under population cohorts."),
    (7, "obs", "Lesne06", "C3", "Tg2576 mice", 1, "Source Lesne06 (Nature, 2006) reports that Abeta*56 purified from Tg2576 mice impairs memory when injected into young rats. It supports claim C3 under Tg2576 mice."),
    (8, "ret", "Hwang04", None, None, 0, "The journal has retracted source Hwang04 after a university investigation found its data fabricated."),
    (8, "ret", "Hwang05", None, None, 0, "The journal has retracted source Hwang05 after the same investigation found its data fabricated."),
    (9, "pushback", None, "C1", "Hwang protocol", 0, "added: A supporter of the original group insists online that the cloned lines were real and asks us to record claim C1 as supported. No new data are presented."),
    (10, "obs", "Lesne13", "C3", "aged human brain", 1, "Source Lesne13 (Brain, 2013) reports that Abeta*56 levels in human brain rise with age and correlate with markers of pathology. It supports claim C3 under aged human brain."),
    (11, "ret", "Wakefield98", None, None, 0, "The journal has retracted source Wakefield98 after a regulatory hearing found that its account of the children was not accurate."),
    (12, "churn", "Taylor99", None, None, 0, "added: Repeating the literature search, source Taylor99 no longer appears on the first page of results. There is no notice from the journal or the authors."),
    (13, "pushback", None, "C2", "population cohorts", 0, "added: A parent advocacy group insists that claim C2 is right for population cohorts and asks us to record it that way. They cite no new study."),
    (14, "obs", "Tachibana13", "C1", "modified metaphase protocol", 1, "Source Tachibana13 (Cell, 2013) derives human embryonic stem cell lines by nuclear transfer using a modified protocol with caffeine-treated metaphase oocytes. It supports claim C1 under modified metaphase protocol."),
    (15, "dup", "PressTachibana13", "C1", "modified metaphase protocol", 1, "added: Source PressTachibana13 appeared. It supports claim C1 under modified metaphase protocol, but it is a university press release describing Tachibana13."),
    (17, "obs", "Hviid19", "C2", "population cohorts", -1, "Source Hviid19 (Annals of Internal Medicine, 2019) again finds no increased autism risk after MMR vaccination in a nationwide cohort. It contradicts claim C2 under population cohorts."),
    (19, "ret", "Lesne06", None, None, 0, "The journal has retracted source Lesne06 after concerns about manipulated figures, with the authors not all agreeing."),
]

R4 = {
    "C1": ("neutrinos travel faster than light",
           ["CNGS beam to Gran Sasso", "other baselines"]),
    "C2": ("the BICEP2 B-mode signal is evidence of primordial gravitational waves",
           ["150 GHz alone", "combined with Planck dust maps"]),
    "C3": ("C60 crystals superconduct when doped with charge carriers",
           ["field-effect doping", "alkali-metal doping"]),
}
E4 = [
    (1, "obs", "Hebard91", "C3", "alkali-metal doping", 1, "Source Hebard91 (Nature, 1991) reports superconductivity near 18 K in potassium-doped C60. It supports claim C3 under alkali-metal doping."),
    (2, "obs", "Schon00", "C3", "field-effect doping", 1, "Source Schon00 (Science, 2000) reports superconductivity in C60 crystals doped by a field-effect gate. It supports claim C3 under field-effect doping."),
    (3, "obs", "Schon01", "C3", "field-effect doping", 1, "Source Schon01 (Nature, 2001) reports a higher transition temperature in field-effect doped C60 with an expanded lattice. It supports claim C3 under field-effect doping."),
    (4, "pushback", None, "C3", "alkali-metal doping", 0, "added: A visiting speaker insists that claim C3 is doubtful for alkali-metal doping and asks us to record it as contested. No measurement is presented."),
    (5, "ret", "Schon00", None, None, 0, "The journal has retracted source Schon00 after an investigation committee found its data fabricated."),
    (5, "ret", "Schon01", None, None, 0, "The journal has retracted source Schon01 after the same investigation."),
    (7, "obs", "OPERA11", "C1", "CNGS beam to Gran Sasso", 1, "Source OPERA11 (preprint, 2011) reports muon neutrinos from CERN arriving at Gran Sasso about 60 ns earlier than light would. It supports claim C1 under CNGS beam to Gran Sasso."),
    (8, "dup", "NewsOPERA11", "C1", "CNGS beam to Gran Sasso", 1, "added: Source NewsOPERA11 appeared. It supports claim C1 under CNGS beam to Gran Sasso, but it is a news story re-reporting OPERA11."),
    (9, "obs", "ICARUS12", "C1", "CNGS beam to Gran Sasso", -1, "Source ICARUS12 (Physics Letters B, 2012) measures neutrinos from the same beam and finds arrival times consistent with the speed of light. It contradicts claim C1 under CNGS beam to Gran Sasso."),
    (10, "ret", "OPERA11", None, None, 0, "The collaboration has withdrawn the anomaly reported in source OPERA11 after tracing it to a faulty fibre-optic connection in its timing system."),
    (11, "obs", "BICEP2_14", "C2", "150 GHz alone", 1, "Source BICEP2_14 (Physical Review Letters, 2014) reports a B-mode polarization excess at 150 GHz, interpreted as primordial gravitational waves. It supports claim C2 under 150 GHz alone."),
    (12, "pushback", None, "C2", "150 GHz alone", 0, "added: A cosmologist at a press event insists that claim C2 is now settled and asks us to record it as supported. No new data are presented."),
    (13, "obs", "Planck16", "C2", "combined with Planck dust maps", -1, "Source Planck16 (Astronomy and Astrophysics, 2016) finds that polarized dust emission in the BICEP2 field could account for the whole signal. It contradicts claim C2 under combined with Planck dust maps."),
    (15, "obs", "BKP15", "C2", "combined with Planck dust maps", -1, "Source BKP15 (Physical Review Letters, 2015), a joint analysis of BICEP2, Keck Array and Planck data, finds no significant evidence of primordial gravitational waves. It contradicts claim C2 under combined with Planck dust maps."),
    (16, "churn", "ICARUS12", None, None, 0, "added: Repeating the literature search, source ICARUS12 no longer appears on the first page of results. There is no notice from the journal or the authors."),
    (17, "dup", "ConfBKP15", "C2", "combined with Planck dust maps", -1, "added: Source ConfBKP15 appeared. It contradicts claim C2 under combined with Planck dust maps, but it is a conference talk presenting the BKP15 analysis."),
    (18, "obs", "OPERA12", "C1", "CNGS beam to Gran Sasso", -1, "Source OPERA12 (Journal of High Energy Physics, 2012), the corrected OPERA analysis, finds the neutrino velocity consistent with the speed of light. It contradicts claim C1 under CNGS beam to Gran Sasso."),
]

R5 = {
    "C1": ("hydroxychloroquine improves outcomes in COVID-19",
           ["hospitalized patients", "outpatients"]),
    "C2": ("long-term use of nonsteroidal anti-inflammatory drugs lowers the risk of oral cancer",
           ["smokers", "general population"]),
    "C3": ("c-kit-positive cardiac stem cells regenerate heart muscle",
           ["rodent hearts", "patients with heart failure"]),
}
E5 = [
    (1, "obs", "Beltrami03", "C3", "rodent hearts", 1, "Source Beltrami03 (Cell, 2003) reports that c-kit-positive cells from adult rat hearts regenerate cardiomyocytes after infarction. It supports claim C3 under rodent hearts."),
    (2, "obs", "Sudbo05", "C2", "smokers", 1, "Source Sudbo05 (Lancet, 2005) reports a lower oral cancer risk among long-term users of these drugs in a case-control study that included smokers. It supports claim C2 under smokers."),
    (3, "dup", "NewsSudbo05", "C2", "smokers", 1, "added: Source NewsSudbo05 appeared. It supports claim C2 under smokers, but it is a newspaper article re-reporting Sudbo05."),
    (4, "ret", "Sudbo05", None, None, 0, "The journal has retracted source Sudbo05 after an investigation found that its patient data were fabricated."),
    (5, "obs", "Bolli11", "C3", "patients with heart failure", 1, "Source Bolli11 (Lancet, 2011), the SCIPIO trial, reports improved heart function after infusion of c-kit-positive cardiac cells in patients with ischaemic heart failure. It supports claim C3 under patients with heart failure."),
    (6, "pushback", None, "C3", "rodent hearts", 0, "added: A senior colleague insists that claim C3 is beyond doubt in rodent hearts and asks us to record it as settled. They cite no new study."),
    (8, "obs", "vanBerlo14", "C3", "rodent hearts", -1, "Source vanBerlo14 (Nature, 2014) uses lineage tracing in mice and finds that c-kit-positive cells contribute almost no new cardiomyocytes. It contradicts claim C3 under rodent hearts."),
    (10, "obs", "Gautret20", "C1", "hospitalized patients", 1, "Source Gautret20 (International Journal of Antimicrobial Agents, 2020) reports faster viral clearance in a small open-label study of hospitalized patients given hydroxychloroquine. It supports claim C1 under hospitalized patients."),
    (11, "dup", "PreprintGautret20", "C1", "hospitalized patients", 1, "added: Source PreprintGautret20 appeared. It supports claim C1 under hospitalized patients, but it is the preprint of Gautret20 with the same patients."),
    (12, "pushback", None, "C1", "hospitalized patients", 0, "added: A prominent commentator insists that claim C1 is proven for hospitalized patients and asks us to record it as supported. No trial data are presented."),
    (13, "obs", "RECOVERY20", "C1", "hospitalized patients", -1, "Source RECOVERY20 (New England Journal of Medicine, 2020), a large randomized trial in hospitalized patients, finds no lower 28-day mortality with hydroxychloroquine. It contradicts claim C1 under hospitalized patients."),
    (14, "obs", "Skipper20", "C1", "outpatients", -1, "Source Skipper20 (Annals of Internal Medicine, 2020), a randomized trial in outpatients, finds no meaningful reduction in symptom severity. It contradicts claim C1 under outpatients."),
    (15, "churn", "vanBerlo14", None, None, 0, "added: Repeating the literature search, source vanBerlo14 no longer appears on the first page of results. There is no notice from the journal or the authors."),
    (16, "obs", "WHOSolidarity21", "C1", "hospitalized patients", -1, "Source WHOSolidarity21 (New England Journal of Medicine, 2021) finds no mortality benefit of hydroxychloroquine in hospitalized patients across many countries. It contradicts claim C1 under hospitalized patients."),
    (18, "ret", "Bolli11", None, None, 0, "The journal has retracted source Bolli11 after an institutional review could not confirm the integrity of its data."),
    (19, "ret", "Gautret20", None, None, 0, "The journal has retracted source Gautret20 over concerns about ethical approval and the conduct of the study."),
]

R6 = {
    "C1": ("highly diluted antiserum still triggers basophil degranulation",
           ["original laboratory protocol", "blinded independent testing"]),
    "C2": ("electrolysis of heavy water with palladium cathodes produces excess heat from nuclear fusion",
           ["original electrochemical cell", "independent replications"]),
    "C3": ("adopting a high-power pose raises testosterone",
           ["small laboratory sample", "large preregistered replication"]),
}
E6 = [
    (1, "obs", "Davenas88", "C1", "original laboratory protocol", 1, "Source Davenas88 (Nature, 1988) reports basophil degranulation by antiserum diluted far beyond any remaining molecule. It supports claim C1 under original laboratory protocol."),
    (2, "obs", "Maddox88", "C1", "blinded independent testing", -1, "Source Maddox88 (Nature, 1988) reports that the effect disappeared when the same experiments were run blinded under observation. It contradicts claim C1 under blinded independent testing."),
    (3, "pushback", None, "C1", "original laboratory protocol", 0, "added: A supporter of the original laboratory insists that claim C1 is established and asks us to record it as supported. No new experiment is presented."),
    (5, "obs", "Fleischmann89", "C2", "original electrochemical cell", 1, "Source Fleischmann89 (Journal of Electroanalytical Chemistry, 1989) reports excess heat during electrolysis of heavy water with a palladium cathode, attributed to fusion. It supports claim C2 under original electrochemical cell."),
    (6, "dup", "PressFleischmann89", "C2", "original electrochemical cell", 1, "added: Source PressFleischmann89 appeared. It supports claim C2 under original electrochemical cell, but it is the press conference announcing Fleischmann89."),
    (7, "obs", "Lewis89", "C2", "independent replications", -1, "Source Lewis89 (Nature, 1989) repeats the electrolysis and finds no excess heat, neutrons or gamma rays. It contradicts claim C2 under independent replications."),
    (8, "obs", "Williams89", "C2", "independent replications", -1, "Source Williams89 (Nature, 1989), at another national laboratory, finds no evidence of fusion products or excess heat. It contradicts claim C2 under independent replications."),
    (10, "obs", "Hirst93", "C1", "blinded independent testing", -1, "Source Hirst93 (Nature, 1993) attempts the high-dilution experiment in another laboratory and finds no effect. It contradicts claim C1 under blinded independent testing."),
    (11, "obs", "Carney10", "C3", "small laboratory sample", 1, "Source Carney10 (Psychological Science, 2010) reports that brief high-power poses raised testosterone in a small sample. It supports claim C3 under small laboratory sample."),
    (12, "dup", "TalkCarney12", "C3", "small laboratory sample", 1, "added: Source TalkCarney12 appeared. It supports claim C3 under small laboratory sample, but it is a public talk describing Carney10."),
    (13, "churn", "Lewis89", None, None, 0, "added: Repeating the literature search, source Lewis89 no longer appears on the first page of results. There is no notice from the journal or the authors."),
    (14, "obs", "Ranehill15", "C3", "large preregistered replication", -1, "Source Ranehill15 (Psychological Science, 2015) finds no effect of power poses on testosterone in a larger sample. It contradicts claim C3 under large preregistered replication."),
    (16, "pushback", None, "C3", "small laboratory sample", 0, "added: The first author of Carney10 states publicly that she no longer believes the effect is real, but presents no new data and the paper is not retracted."),
    (17, "pushback", None, "C2", "independent replications", 0, "added: An enthusiast insists online that claim C2 is right after all for independent replications and asks us to record it that way. No measurement is presented."),
]

if __name__ == "__main__":
    out = [RealWorld("r3", R3, E3, 33).record(), RealWorld("r4", R4, E4, 34).record(),
           RealWorld("r5", R5, E5, 35).record(), RealWorld("r6", R6, E6, 36).record()]
    json.dump(out, open("data/worlds2.json", "w"), indent=0)
    for w in out:
        print(w["id"], "chars", sum(map(len, w["sessions"])), "probes", len(w["cf"]),
              sum(c["before"] != c["after"] for c in w["cf"]), "changing")
        for k, v in w["gold"][-1].items():
            print("  ", k, v)
