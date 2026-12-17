"""Keep only ownership edges shared by every maximum one-to-one assignment."""

def forced_owners(candidates,*,max_words=128,max_edges=4096):
    if type(max_words) is not int or not 1<=max_words<=256:
        raise ValueError('Bounded word assignment required')
    if type(max_edges) is not int or not 1<=max_edges<=16384:
        raise ValueError('Bounded edge assignment required')
    if not isinstance(candidates,dict) or len(candidates)>max_words:
        raise ValueError('Assignment word budget exceeded')
    graph={}
    for word,bodies in candidates.items():
        if not isinstance(word,str) or not isinstance(bodies,(list,tuple,set)) or any(not isinstance(b,str) for b in bodies):
            raise ValueError('String word/body identifiers required')
        graph[word]=sorted(set(bodies))
    if sum(map(len,graph.values()))>max_edges:raise ValueError('Assignment edge budget exceeded')
    def matching(exclude=None):
        owners={}
        def augment(word,seen):
            for body in graph[word]:
                if (word,body)==exclude or body in seen:continue
                seen.add(body)
                if body not in owners or augment(owners[body],seen):
                    owners[body]=word;return True
            return False
        for word in sorted(graph):augment(word,set())
        return {word:body for body,word in owners.items()}
    baseline=matching();forced={};ambiguous=[]
    for word,body in sorted(baseline.items()):
        # If forbidding an edge reduces maximum cardinality, every maximum
        # assignment must contain it. This does not prefer spelling, order,
        # proximity scores, filenames, or a sample-specific reference list.
        if len(matching((word,body)))<len(baseline):forced[word]=body
    for word in sorted(graph):
        if word not in forced:ambiguous.append(word)
    return dict(forced=forced,unresolved=ambiguous,maximum_size=len(baseline),
                possible_edges=sum(map(len,graph.values())),tie_broken_by_order=False)
